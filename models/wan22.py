"""
Wan 2.2 TI2V-5B Optimized Pipeline

Runs Alibaba's Wan 2.2 Text-to-Video model with INT4 quantization on consumer GPUs.
Recorded readings on an RTX 5090 (benchmarks/vram_usage.md): ~25GB allocated in bf16,
~16GB with INT4.

Supported resolutions (TI2V-5B):
- 1280x704 (landscape)
- 704x1280 (portrait)
"""

import os
import sys
import torch
from typing import Optional, Tuple, Literal
from tqdm import tqdm

# Add parent path for utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.memory import get_vram_usage, clear_vram, offload_models, print_vram_status
from utils.quantization import quantize_model_int4, QuantizationType
from utils.fp4 import apply_precision, detect_availability, detect_capability, quantizes_on_cpu
from utils.precision import expected_speed_note, select_backend
from utils.cache_policy import StepCachePolicy, linear_threshold_schedule
from utils.caching import StepCache, cfg_note, relative_l1_distance


class Wan22Pipeline:
    """
    Optimized Wan 2.2 TI2V-5B pipeline for consumer GPUs.

    Uses INT4 quantization; memory allocated read ~25GB in bf16 and ~16GB with INT4 on an
    RTX 5090 (benchmarks/vram_usage.md). Other cards have not been tried.

    Example:
        pipeline = Wan22Pipeline(
            checkpoint_dir="/path/to/Wan2.2-TI2V-5B",
            wan_repo_path="/path/to/Wan2.2"
        )
        pipeline.load(quantization="int4")
        video = pipeline.generate("A cat walking in a garden")
        pipeline.save_video(video, "output.mp4")
    """

    # Supported sizes for TI2V-5B
    SUPPORTED_SIZES = {
        "landscape": (1280, 704),
        "portrait": (704, 1280),
    }

    def __init__(
        self,
        checkpoint_dir: str,
        wan_repo_path: str,
        device: str = "cuda:0",
    ):
        """
        Initialize the Wan 2.2 pipeline.

        Args:
            checkpoint_dir: Path to Wan2.2-TI2V-5B checkpoint directory
            wan_repo_path: Path to Wan2.2 repository (contains wan/ module)
            device: CUDA device to use
        """
        self.checkpoint_dir = checkpoint_dir
        self.wan_repo_path = wan_repo_path
        self.device = torch.device(device)

        # Add Wan repo to path
        if wan_repo_path not in sys.path:
            sys.path.insert(0, wan_repo_path)

        # Models (loaded later)
        self.t5 = None
        self.vae = None
        self.dit = None
        self.config = None
        self.scheduler = None
        self.selection = None

        self._loaded = False

    def load(
        self,
        quantization: QuantizationType = "int4",
        precision: str = None,
        goal: str = "memory",
        verbose: bool = True
    ) -> "Wan22Pipeline":
        """
        Load all model components with optional quantization.

        Args:
            quantization: Legacy quantization type ("int4", "int8", or "none"). Kept
                for backwards compatibility; `precision` takes priority when given.
            precision: Precision backend: "auto", "nvfp4", "fp8", "int4", "int8" or
                "bf16". Only "nvfp4"/"fp8" reduce latency as well as VRAM, and they
                require Blackwell / Ada respectively.
            goal: "memory" or "speed"; decides what "auto" resolves to.
            verbose: Whether to print loading progress

        Returns:
            Self for chaining
        """
        if precision is None:
            precision = "bf16" if quantization == "none" else quantization

        self.selection = select_backend(
            precision, detect_capability(), detect_availability(), goal=goal
        )
        resolved = self.selection.precision
        # Import Wan modules
        from wan.configs import WAN_CONFIGS
        from wan.modules.model import WanModel
        from wan.modules.t5 import T5EncoderModel
        from wan.modules.vae2_2 import Wan2_2_VAE
        from wan.utils.fm_solvers import FlowDPMSolverMultistepScheduler

        self.config = WAN_CONFIGS["ti2v-5B"]

        if verbose:
            print("=" * 60)
            print(f"Loading Wan 2.2 TI2V-5B ({resolved})")
            print("=" * 60)
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"Checkpoint: {self.checkpoint_dir}")
            print()

        # 1. Load T5 text encoder
        if verbose:
            print("1. Loading T5 text encoder...")
        t5_path = os.path.join(self.checkpoint_dir, "models_t5_umt5-xxl-enc-bf16.pth")
        self.t5 = T5EncoderModel(
            text_len=self.config.text_len,
            dtype=self.config.t5_dtype,
            device=self.device,
            checkpoint_path=t5_path,
            tokenizer_path=os.path.join(self.checkpoint_dir, "google/umt5-xxl"),
            shard_fn=None,
        )
        if verbose:
            print(f"   T5 VRAM: {get_vram_usage():.2f} GB")

        # 2. Load VAE
        if verbose:
            print("\n2. Loading VAE...")
        vae_path = os.path.join(self.checkpoint_dir, "Wan2.2_VAE.pth")
        self.vae = Wan2_2_VAE(
            vae_pth=vae_path,
            device=self.device,
        )
        if verbose:
            print(f"   After VAE VRAM: {get_vram_usage():.2f} GB")

        # 3. Load DiT transformer on CPU
        if verbose:
            print("\n3. Loading DiT transformer...")
        self.dit = WanModel.from_pretrained(self.checkpoint_dir, device="cpu")
        if verbose:
            print("   DiT loaded on CPU")

        # 4/5. Quantize and place the DiT.
        # Weight-only backends are applied on CPU so the bf16 weights never have to
        # fit in VRAM; the torchao compute backends need the module on the device
        # first. Previously this branch always called the INT4 helper, so asking for
        # int8 silently produced an int4 model.
        if verbose:
            print(f"\n4. Applying {resolved} to DiT...")
            print(f"   {self.selection.explain()}")
            print(f"   {expected_speed_note(resolved)}")

        if resolved == "bf16":
            self.dit = self.dit.to(self.device)
        elif quantizes_on_cpu(resolved):
            apply_precision(self.dit, resolved, verbose=False)
            self.dit = self.dit.to(self.device)
        else:
            self.dit = self.dit.to(self.device)
            apply_precision(self.dit, resolved, verbose=False)

        self.dit.eval()
        clear_vram()
        if verbose:
            print(f"   After DiT on GPU: {get_vram_usage():.2f} GB")

        # Setup scheduler
        self.scheduler = FlowDPMSolverMultistepScheduler(
            num_train_timesteps=1000,
            shift=1,
            use_dynamic_shifting=False,
        )

        self._loaded = True

        if verbose:
            print()
            print_vram_status()
            print()

        return self

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        size: Literal["landscape", "portrait"] = "landscape",
        num_frames: int = 33,
        num_steps: int = 30,
        guidance_scale: float = 5.0,
        seed: int = -1,
        cache: bool = False,
        cache_threshold: float = 0.15,
        timestep_aware: bool = False,
        verbose: bool = True,
    ) -> torch.Tensor:
        """
        Generate a video from a text prompt.

        Args:
            prompt: Text description of the video to generate
            negative_prompt: What to avoid (uses default Chinese prompt if None)
            size: "landscape" (1280x704) or "portrait" (704x1280)
            num_frames: Number of frames (must be 4n+1: 17, 21, 25, 29, 33, 49, 81, etc.)
            num_steps: Number of diffusion steps (30 recommended)
            guidance_scale: Classifier-free guidance scale (5.0 recommended). At or
                below 1.0 the unconditional pass is skipped entirely, halving the
                transformer work per step -- but quality only holds on a
                guidance-distilled checkpoint.
            seed: Random seed (-1 for random)
            cache: Reuse the previous noise prediction on steps the policy judges
                redundant. A reused step skips both CFG passes.
            cache_threshold: Accumulated-change budget before forcing a recompute.
            timestep_aware: Use a decreasing threshold schedule rather than a flat
                one -- permissive early, strict late. Experimental.
            verbose: Whether to print progress

        Returns:
            Video tensor of shape (C, T, H, W)
        """
        if not self._loaded:
            raise RuntimeError("Pipeline not loaded. Call .load() first.")

        from wan.utils.fm_solvers import get_sampling_sigmas, retrieve_timesteps

        # Get dimensions
        width, height = self.SUPPORTED_SIZES[size]
        if negative_prompt is None:
            negative_prompt = self.config.sample_neg_prompt

        if verbose:
            print(f"Generating: {width}x{height}, {num_frames} frames, {num_steps} steps")
            print(f"Prompt: '{prompt[:80]}{'...' if len(prompt) > 80 else ''}'")

        # Setup seed
        if seed < 0:
            import random
            seed = random.randint(0, 2**32 - 1)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        # Calculate latent shape
        vae_stride = self.config.vae_stride  # (4, 16, 16)
        target_shape = (
            self.vae.model.z_dim,  # 48
            (num_frames - 1) // vae_stride[0] + 1,
            height // vae_stride[1],
            width // vae_stride[2],
        )

        # Encode text
        with torch.no_grad():
            context = self.t5([prompt], self.device)
            context_null = self.t5([negative_prompt], self.device)

        # Create initial noise
        noise = torch.randn(
            target_shape[0], target_shape[1], target_shape[2], target_shape[3],
            dtype=torch.float32, device=self.device, generator=seed_g
        )

        # Setup timesteps
        sampling_sigmas = get_sampling_sigmas(num_steps, self.config.sample_shift)
        timesteps, _ = retrieve_timesteps(self.scheduler, device=self.device, sigmas=sampling_sigmas)

        # Calculate seq_len
        patch_size = self.config.patch_size
        seq_len = (target_shape[2] * target_shape[3]) // (patch_size[1] * patch_size[2]) * target_shape[1]

        # Create masks
        mask2 = torch.ones(1, 1, target_shape[1], target_shape[2], target_shape[3],
                          device=self.device, dtype=torch.float32)

        # Prepare context args
        arg_c = {'context': context, 'seq_len': seq_len}
        arg_null = {'context': context_null, 'seq_len': seq_len}

        # Denoising loop
        latent = noise
        iterator = tqdm(timesteps, desc="Generating") if verbose else timesteps

        # Above 1.0 CFG needs a second, unconditional transformer pass per step.
        do_cfg = guidance_scale > 1.0
        if verbose:
            print(f"   {cfg_note(guidance_scale)}")

        # Caching is applied to the combined noise prediction rather than to an
        # internal residual: this loop calls the DiT directly, so a reused step skips
        # both the conditional and unconditional pass. Consecutive predictions are
        # close for the same reason residual caching works, but this is the coarser
        # of the two formulations -- validate quality against the bf16 baseline.
        policy = None
        if cache:
            threshold = (
                linear_threshold_schedule(cache_threshold * 2.0, cache_threshold * 0.25)
                if timestep_aware
                else cache_threshold
            )
            policy = StepCachePolicy(
                threshold=threshold,
                total_steps=num_steps,
                warmup_steps=2,
                cooldown_steps=2,
            )
            policy.reset()
        cached_pred = None
        previous_latent = None

        with torch.amp.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
            for step_index, t in enumerate(iterator):
                # Prepare timestep
                timestep = torch.tensor([t], device=self.device)
                temp_ts = (mask2[0][0][:, ::2, ::2] * timestep).flatten()
                temp_ts = torch.cat([
                    temp_ts,
                    temp_ts.new_ones(seq_len - temp_ts.size(0)) * timestep
                ])
                timestep = temp_ts.unsqueeze(0)

                if policy is None:
                    should_compute = True
                elif cached_pred is None or previous_latent is None:
                    should_compute = policy.force_compute()
                else:
                    should_compute = policy.should_compute(
                        step_index, relative_l1_distance(latent, previous_latent)
                    )

                if policy is not None:
                    previous_latent = latent.detach().clone()

                if should_compute:
                    noise_pred_cond = self.dit([latent], t=timestep, **arg_c)[0]
                    if do_cfg:
                        noise_pred_uncond = self.dit([latent], t=timestep, **arg_null)[0]
                        noise_pred = noise_pred_uncond + guidance_scale * (
                            noise_pred_cond - noise_pred_uncond
                        )
                    else:
                        noise_pred = noise_pred_cond
                    cached_pred = noise_pred.detach()
                else:
                    noise_pred = cached_pred

                # Scheduler step
                latent = self.scheduler.step(
                    noise_pred.unsqueeze(0), t, latent.unsqueeze(0),
                    return_dict=False, generator=seed_g
                )[0].squeeze(0)

        # Offload models before VAE decode
        if verbose:
            print("Offloading models for VAE decode...")
        self.dit.cpu()
        self.t5.model.cpu()
        if policy is not None and verbose:
            print(f"   {policy.stats.summary()}")
        self.last_cache_stats = policy.stats if policy is not None else None

        del noise, context, context_null, arg_c, arg_null, mask2
        torch.cuda.synchronize()
        clear_vram()

        # VAE decode
        if verbose:
            print("Decoding with VAE...")
        with torch.no_grad():
            video = self.vae.decode([latent])

        return video[0]

    def save_video(
        self,
        video: torch.Tensor,
        output_path: str,
        fps: int = 24
    ) -> str:
        """
        Save generated video to file.

        Args:
            video: Video tensor from generate()
            output_path: Path to save video
            fps: Frames per second

        Returns:
            Path to saved video
        """
        from wan.utils.utils import save_video
        save_video(video, output_path, fps=fps)

        file_size = os.path.getsize(output_path) / 1024
        print(f"Video saved: {output_path} ({file_size:.1f} KB)")

        return output_path

    def reload_models(self) -> None:
        """Reload models to GPU after offloading."""
        if self.dit is not None:
            self.dit.to(self.device)
        if self.t5 is not None:
            self.t5.model.to(self.device)
        clear_vram()
