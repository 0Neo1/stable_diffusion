#!/usr/bin/env python3
"""
Example usage of the Stable Diffusion generator module.

This file demonstrates how to use the StableDiffusionGenerator class
in your own Python scripts.
"""

from stable_diffusion import StableDiffusionGenerator


def example_basic_generation():
    """Basic example: Generate a single image."""
    print("\n" + "="*60)
    print("Example 1: Basic Image Generation")
    print("="*60)

    # Initialize generator
    generator = StableDiffusionGenerator()

    # Generate image
    images = generator.generate(
        prompt="a beautiful sunset over mountains, highly detailed, 4k"
    )

    # Save image
    generator.save_images(images, prefix="sunset")


def example_advanced_generation():
    """Advanced example: Generate multiple images with custom parameters."""
    print("\n" + "="*60)
    print("Example 2: Advanced Image Generation")
    print("="*60)

    # Initialize generator
    generator = StableDiffusionGenerator()

    # Generate multiple images with custom settings
    images = generator.generate(
        prompt="a cute cat wearing a wizard hat, digital art, highly detailed",
        negative_prompt="blurry, low quality, distorted, ugly",
        num_inference_steps=50,
        guidance_scale=8.5,
        width=512,
        height=512,
        seed=42,  # Use seed for reproducibility
        num_images=2
    )

    # Save images
    generator.save_images(images, prefix="wizard_cat")


def example_portrait_generation():
    """Example: Generate a portrait with custom dimensions."""
    print("\n" + "="*60)
    print("Example 3: Portrait Generation")
    print("="*60)

    # Initialize generator
    generator = StableDiffusionGenerator()

    # Generate portrait with taller aspect ratio
    images = generator.generate(
        prompt="portrait of a cyberpunk character, neon lights, futuristic city, highly detailed",
        negative_prompt="blurry, low quality, disfigured, bad anatomy",
        num_inference_steps=50,
        guidance_scale=9.0,
        width=512,
        height=768,  # Taller for portrait
        num_images=1
    )

    # Save to custom directory
    generator.save_images(images, output_dir="portraits", prefix="cyberpunk")


def example_batch_generation():
    """Example: Generate multiple different images efficiently."""
    print("\n" + "="*60)
    print("Example 4: Batch Generation")
    print("="*60)

    # Initialize generator once
    generator = StableDiffusionGenerator()

    # List of prompts to generate
    prompts = [
        "a serene japanese garden with cherry blossoms",
        "a majestic lion in the savanna, golden hour",
        "abstract geometric patterns, vibrant colors",
        "a cozy cottage in the forest, autumn colors"
    ]

    # Generate and save each
    for i, prompt in enumerate(prompts):
        print(f"\nGenerating image {i+1}/{len(prompts)}: {prompt}")

        images = generator.generate(
            prompt=f"{prompt}, highly detailed, 4k",
            negative_prompt="blurry, low quality",
            num_inference_steps=30,  # Use fewer steps for faster batch processing
            guidance_scale=7.5
        )

        generator.save_images(images, prefix=f"batch_{i+1}")


def example_with_different_model():
    """Example: Use a different Stable Diffusion model."""
    print("\n" + "="*60)
    print("Example 5: Using Different Model")
    print("="*60)

    # Initialize with Stable Diffusion 1.5 (uses less memory)
    generator = StableDiffusionGenerator(
        model_id="runwayml/stable-diffusion-v1-5"
    )

    # Generate image
    images = generator.generate(
        prompt="a fantasy castle on a floating island, magical atmosphere",
        num_inference_steps=40
    )

    # Save image
    generator.save_images(images, prefix="fantasy_castle")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("Stable Diffusion - Example Usage")
    print("="*60)
    print("\nThis script demonstrates various ways to use the generator.")
    print("You can uncomment the examples you want to run.\n")

    # Uncomment the examples you want to run:

    # Example 1: Basic generation
    example_basic_generation()

    # Example 2: Advanced with custom parameters
    # example_advanced_generation()

    # Example 3: Portrait generation
    # example_portrait_generation()

    # Example 4: Batch generation (generates multiple images)
    # example_batch_generation()

    # Example 5: Different model
    # example_with_different_model()

    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()
