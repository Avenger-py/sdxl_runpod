import runpod
import time 
from PIL import Image
import io
import base64
import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer, CLIPTextModelWithProjection
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


# wget -O unet/sdxl_lightning_4step_unet.safetensors https://huggingface.co/ByteDance/SDXL-Lightning/resolve/main/sdxl_lightning_4step_unet.safetensors?download=true
# wget -O ./text_encoder/model.fp16.safetensors https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/text_encoder/model.fp16.safetensors?download=true
# wget -O text_encoder_2/model.fp16.safetensors https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/text_encoder/model.fp16.safetensors?download=true
# wget -O vae/diffusion_pytorch_model.safetensors https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/vae/diffusion_pytorch_model.fp16.safetensors?download=true
# wget -O sd_xl_base_1.0.safetensors https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors?download=true

# Load parts
model_id = "stabilityai/stable-diffusion-xl-base-1.0"

# Load VAE
vae = AutoencoderKL.from_pretrained(
    model_id, subfolder="vae", torch_dtype=torch.float16
).to("cuda")

# First text encoder + tokenizer
text_encoder = CLIPTextModel.from_pretrained(
    model_id, subfolder="text_encoder", torch_dtype=torch.float16
).to("cuda")

tokenizer = CLIPTokenizer.from_pretrained(
    model_id, subfolder="tokenizer"
)

text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
    model_id, subfolder="text_encoder_2", torch_dtype=torch.float16
).to("cuda")

tokenizer_2 = CLIPTokenizer.from_pretrained(
    model_id, subfolder="tokenizer_2"
)

# UNet
unet = UNet2DConditionModel.from_pretrained(
    model_id, subfolder="unet", torch_dtype=torch.float16
).to("cuda")

# Scheduler
scheduler = EulerDiscreteScheduler.from_pretrained(
    model_id, subfolder="scheduler"
)

# Assemble pipeline
pipe = StableDiffusionXLPipeline(
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=tokenizer,
    text_encoder_2=text_encoder_2,
    tokenizer_2=tokenizer_2,
    unet=unet,
    scheduler=scheduler
)

print("Loaded all components successfully.")

pipe = pipe.to("cuda")


def inference(
        prompt,
        height=1024,
        width=1024,
        num_images_per_prompt=1,
        num_inference_steps=4,
        negative_prompt=None,
        guidance_scale=7.5,
        seed=0
    ):
    """
    Run inference with the given prompt and parameters.
    
    Args:
        prompt (str): The text prompt for image generation.
        num_inference_steps (int): Number of inference steps.
        guidance_scale (float): Guidance scale for classifier-free guidance.
    
    Returns:
        Generated image.
    """
    generator = torch.manual_seed(seed)  # For reproducibility
    return pipe (
            prompt, 
            num_inference_steps=num_inference_steps,
            height=height,
            width=width,
            num_images_per_prompt=num_images_per_prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale, 
            generator=generator
        )



def handler(event):
#   This function processes incoming requests to your Serverless endpoint.
#
#    Args:
#        event (dict): Contains the input data and request metadata
#       
#    Returns:
#       Any: The result to be returned to the client
    
    # Extract input data
    print(f"Worker Start")
    input = event['input']
    
    prompt = input.get('prompt')
    height = input.get('height', 1024)
    width = input.get('width', 1024)
    num_images_per_prompt = input.get('num_images_per_prompt', 1)
    num_inference_steps = 4 #input.get('num_inference_steps', 4)
    negative_prompt = input.get('negative_prompt', None)
    guidance_scale = input.get('guidance_scale', 0.0)
    seed = input.get('seed', 0)

    # Run inference
    start_time = time.time()
    result = inference(
        prompt=prompt,
        height=height,
        width=width,
        num_images_per_prompt=num_images_per_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed
    ).images[0]
    
    
    # Convert to Base64 string
    buffered = io.BytesIO()
    result.save(buffered, format="PNG")  # you can use JPEG or other formats too
    img_bytes = buffered.getvalue()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    return {
        'result': img_b64,
        'time_taken': time.time() - start_time
    }

# Start the Serverless function when the script is run
if __name__ == '__main__':
    runpod.serverless.start({'handler': handler })