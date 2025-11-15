# Stable Diffusion Image Generation for Google Colab

This repository contains a complete, ready-to-use Google Colab notebook for generating images using Stable Diffusion AI.

## Quick Start (Google Colab)

1. Open the notebook in Google Colab:
   - Upload `stable_diffusion_colab.ipynb` to Google Colab, or
   - Use File > Open Notebook in Colab and select the file from GitHub

2. Enable GPU:
   - Go to Runtime > Change runtime type
   - Select "GPU" (T4 or better) as Hardware accelerator
   - Click Save

3. Run the cells in order:
   - Click Runtime > Run all, or
   - Run each cell sequentially with Shift+Enter

4. Customize and generate:
   - Modify the prompt in the interactive generation cell
   - Experiment with different parameters
   - Generate as many images as you want!

## Features

- **Easy Setup**: One-click installation of all dependencies
- **GPU Accelerated**: Automatically uses GPU if available
- **Memory Optimized**: Includes attention slicing for efficient memory usage
- **Flexible Parameters**: Control steps, guidance, image size, and more
- **Multiple Images**: Generate multiple variations in one run
- **Reproducible**: Use seeds to recreate specific images
- **Auto-Save**: Helper functions to save generated images

## What's Included

### Files

- `stable_diffusion_colab.ipynb` - Main Google Colab notebook
- `stable_diffusion.py` - Standalone Python script version
- `requirements.txt` - Python dependencies
- `README.md` - This file

### Notebook Contents

1. **Dependency Installation** - Installs PyTorch, Diffusers, and required libraries
2. **Library Imports** - Imports and GPU detection
3. **Model Loading** - Downloads and loads Stable Diffusion model
4. **Helper Functions** - Easy-to-use generation and save functions
5. **Examples** - Pre-configured examples to get started
6. **Interactive Cell** - Customizable generation interface

## Usage Examples

### Basic Generation

```python
images = generate_image(
    prompt="a beautiful sunset over mountains, highly detailed, 4k",
    negative_prompt="blurry, low quality"
)
```

### Advanced Generation

```python
images = generate_image(
    prompt="portrait of a cyberpunk character, neon lights, futuristic",
    negative_prompt="blurry, low quality, disfigured",
    num_inference_steps=50,
    guidance_scale=9.0,
    width=512,
    height=768,
    seed=42,
    num_images=2
)
```

### Save Images

```python
save_images(images, prefix="my_artwork")
```

## Parameters Explained

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| `prompt` | Text description of desired image | Any descriptive text |
| `negative_prompt` | What to avoid in the image | "blurry, low quality" |
| `num_inference_steps` | Denoising steps (quality vs speed) | 20-50 |
| `guidance_scale` | How closely to follow prompt | 7.0-10.0 |
| `width` | Image width in pixels | 512, 768 |
| `height` | Image height in pixels | 512, 768 |
| `seed` | Random seed for reproducibility | Any integer or None |
| `num_images` | Number of images to generate | 1-4 |

## Tips for Better Results

### Prompt Engineering

- **Be Specific**: "golden retriever puppy playing in a sunny garden" vs "dog"
- **Add Quality Terms**: "highly detailed", "4k", "professional photography"
- **Specify Style**: "digital art", "oil painting", "photorealistic", "anime style"
- **Lighting**: "soft lighting", "dramatic shadows", "golden hour"
- **Composition**: "centered", "close-up", "wide angle"

### Good Negative Prompts

- General: "blurry, low quality, distorted, ugly, watermark"
- People: "disfigured, bad anatomy, extra limbs, mutated hands"
- Artistic: "amateur, poorly drawn, low resolution"

### Parameter Tuning

- **Quick Testing**: 20-30 steps, guidance 7.5
- **Final Generation**: 50+ steps, guidance 8-10
- **Creative/Abstract**: Lower guidance (5-7)
- **Literal/Precise**: Higher guidance (10-15)

### Memory Management

If you encounter out-of-memory errors:
1. Reduce image size (e.g., 512x512 instead of 768x768)
2. Reduce number of steps
3. Generate one image at a time
4. Restart runtime and try again

## Available Models

The notebook uses `stabilityai/stable-diffusion-2-1` by default. You can try:

- `stabilityai/stable-diffusion-2-1` - Latest version, best quality
- `runwayml/stable-diffusion-v1-5` - Faster, uses less memory
- `stabilityai/stable-diffusion-2-1-base` - Base model without upscaling

To change models, modify the `model_id` variable in Step 3 and re-run that cell.

## Local Installation (Outside Colab)

If you want to run locally:

```bash
# Clone or download this repository
git clone <your-repo-url>
cd stable_diffusion

# Install dependencies
pip install -r requirements.txt

# Run the Python script
python stable_diffusion.py
```

**Requirements:**
- Python 3.8+
- NVIDIA GPU with 6GB+ VRAM (recommended)
- CUDA toolkit installed

## Troubleshooting

### "Out of memory" error
- Use smaller image size (512x512)
- Reduce number of inference steps
- Generate fewer images at once
- Restart the runtime

### Model download is slow
- First run downloads ~5GB model
- Be patient, it's a one-time download
- Subsequent runs use cached model

### Images are low quality
- Increase inference steps (50+)
- Improve your prompt with more details
- Add quality keywords
- Adjust guidance scale

### Runtime disconnected
- Colab free tier has usage limits
- Save your images before timeout
- Consider Colab Pro for longer sessions

## Example Prompts

Here are some prompts to get you started:

1. **Landscape**: "a serene japanese garden with cherry blossoms, koi pond, stone lanterns, misty morning, highly detailed, 4k photography"

2. **Portrait**: "portrait of a wise old wizard with long white beard, magical staff, mystical robes, fantasy art, detailed face, dramatic lighting"

3. **Animal**: "a majestic lion with flowing mane, golden hour lighting, professional wildlife photography, shallow depth of field, 4k"

4. **Sci-Fi**: "futuristic cityscape at night, flying cars, neon signs, cyberpunk aesthetic, rain-slicked streets, highly detailed"

5. **Abstract**: "abstract geometric patterns, vibrant colors, mandala design, symmetrical, digital art, high contrast"

## License

This code is provided as-is for educational and personal use. Stable Diffusion models have their own licenses - please check the model card on HuggingFace for details.

## Credits

- Stable Diffusion by Stability AI
- Diffusers library by HuggingFace
- Built for easy use in Google Colab

## Support

If you encounter issues:
1. Check the Troubleshooting section
2. Make sure GPU is enabled in Colab
3. Try restarting the runtime
4. Check HuggingFace Diffusers documentation

## What's Next?

After getting comfortable with basic generation, you can explore:
- img2img (modify existing images)
- Inpainting (edit parts of images)
- ControlNet (more precise control)
- Fine-tuning on your own images
- Different Stable Diffusion models

Happy generating!
