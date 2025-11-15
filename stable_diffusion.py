#!/usr/bin/env python3
"""
Stable Diffusion Image Generation Script

This script provides a command-line interface for generating images using Stable Diffusion.
It can also be imported as a module for use in other Python scripts.

Usage:
    python stable_diffusion.py --prompt "your prompt here"
    python stable_diffusion.py --prompt "sunset over mountains" --steps 50 --guidance 8.0

For help:
    python stable_diffusion.py --help
"""

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image
import argparse
import os
from datetime import datetime


class StableDiffusionGenerator:
    """
    A class to handle Stable Diffusion image generation.
    """

    def __init__(self, model_id="stabilityai/stable-diffusion-2-1", device=None):
        """
        Initialize the Stable Diffusion generator.

        Args:
            model_id (str): HuggingFace model ID
            device (str): Device to use ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.model_id = model_id

        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"Using device: {self.device}")
        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

        self.pipe = None
        self._load_model()

    def _load_model(self):
        """Load the Stable Diffusion model."""
        print(f"Loading model: {self.model_id}")

        # Determine data type based on device
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Load pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False
        )

        # Use faster scheduler
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )

        # Move to device
        self.pipe = self.pipe.to(self.device)

        # Enable optimizations for GPU
        if self.device == "cuda":
            self.pipe.enable_attention_slicing()
            self.pipe.enable_vae_slicing()

        print("Model loaded successfully!")

    def generate(
        self,
        prompt,
        negative_prompt="",
        num_inference_steps=50,
        guidance_scale=7.5,
        width=512,
        height=512,
        seed=None,
        num_images=1
    ):
        """
        Generate images from a text prompt.

        Args:
            prompt (str): Text description of the image
            negative_prompt (str): Things to avoid in the image
            num_inference_steps (int): Number of denoising steps
            guidance_scale (float): How closely to follow the prompt
            width (int): Image width (must be multiple of 8)
            height (int): Image height (must be multiple of 8)
            seed (int): Random seed for reproducibility
            num_images (int): Number of images to generate

        Returns:
            list: List of PIL Image objects
        """
        # Validate dimensions
        if width % 8 != 0 or height % 8 != 0:
            raise ValueError("Width and height must be multiples of 8")

        # Set random seed if provided
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            print(f"Using seed: {seed}")

        print(f"\nGenerating {num_images} image(s)...")
        print(f"Prompt: '{prompt}'")
        print(f"Steps: {num_inference_steps}, Guidance: {guidance_scale}, Size: {width}x{height}")

        # Generate images
        with torch.autocast(self.device):
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else None,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
                num_images_per_prompt=num_images
            )

        print("Generation complete!")
        return result.images

    def save_images(self, images, output_dir="outputs", prefix="generated"):
        """
        Save generated images to files.

        Args:
            images (list): List of PIL Image objects
            output_dir (str): Directory to save images
            prefix (str): Prefix for filenames

        Returns:
            list: List of saved file paths
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        saved_paths = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for i, image in enumerate(images):
            filename = f"{prefix}_{timestamp}_{i+1}.png"
            filepath = os.path.join(output_dir, filename)
            image.save(filepath)
            saved_paths.append(filepath)
            print(f"Saved: {filepath}")

        return saved_paths


def main():
    """Command-line interface for Stable Diffusion generation."""
    parser = argparse.ArgumentParser(
        description="Generate images using Stable Diffusion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --prompt "a beautiful sunset"
  %(prog)s --prompt "cyberpunk city" --steps 50 --guidance 9.0
  %(prog)s --prompt "cute cat" --num-images 4 --seed 42
  %(prog)s --prompt "portrait" --width 512 --height 768
        """
    )

    # Required arguments
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text description of the image to generate"
    )

    # Optional arguments
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="blurry, low quality, distorted",
        help="Things to avoid in the image (default: 'blurry, low quality, distorted')"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of inference steps (default: 50)"
    )

    parser.add_argument(
        "--guidance",
        type=float,
        default=7.5,
        help="Guidance scale (default: 7.5)"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Image width in pixels (must be multiple of 8, default: 512)"
    )

    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Image height in pixels (must be multiple of 8, default: 512)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: random)"
    )

    parser.add_argument(
        "--num-images",
        type=int,
        default=1,
        help="Number of images to generate (default: 1)"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="stabilityai/stable-diffusion-2-1",
        help="Model ID from HuggingFace (default: stabilityai/stable-diffusion-2-1)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for generated images (default: outputs)"
    )

    parser.add_argument(
        "--prefix",
        type=str,
        default="generated",
        help="Prefix for output filenames (default: generated)"
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu", "auto"],
        default="auto",
        help="Device to use (default: auto)"
    )

    args = parser.parse_args()

    # Handle device selection
    device = None if args.device == "auto" else args.device

    # Initialize generator
    print("=" * 60)
    print("Stable Diffusion Image Generator")
    print("=" * 60)

    generator = StableDiffusionGenerator(model_id=args.model, device=device)

    # Generate images
    print("\n" + "=" * 60)
    images = generator.generate(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        seed=args.seed,
        num_images=args.num_images
    )

    # Save images
    print("\n" + "=" * 60)
    saved_paths = generator.save_images(
        images,
        output_dir=args.output_dir,
        prefix=args.prefix
    )

    print("\n" + "=" * 60)
    print(f"Successfully generated {len(images)} image(s)!")
    print(f"Images saved to: {args.output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
