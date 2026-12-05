# RadioLatent

RadioLatent helps dataset owners verify whether a text-to-image diffusion model was fine-tuned on their images. It uses a surrogate variational autoencoder (VAE) to embed a learned watermark in selected training images before release. For black-box verification, RadioLatent uses a statistical hypothesis test to determine whether watermark scores from the suspect model's outputs are systematically higher than those from a reference model.

## Setup

Run these commands from the release directory with Python 3.9 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m radiolatent --help
```

The frozen surrogate VAE is [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse), loaded at a fixed revision. The first model run downloads the VAE.

## Pretrained weights and watermark training

`pretrain_weights/radiolatent_coco.safetensors` contains the watermark injector, the watermark extractor, and the signature generator from the joint MS-COCO pretraining checkpoint.

For the Pokémon experiment, place the original Pokémon images in `./pokemon/original_images` and keep each `.txt` caption next to its image with the same filename stem.

```bash
python -m radiolatent train --input ./pokemon/original_images \
  --output ./outputs/pokemon/adapted.safetensors
```

For pretraining, add `--from-scratch` and point `--input` to the MS-COCO image directory.

## Watermark injection

Use the adapted checkpoint to watermark the Pokémon images. Matching `.txt` captions are copied alongside the watermarked images.

```bash
python -m radiolatent inject --input ./pokemon/original_images \
  --weights ./outputs/pokemon/adapted.safetensors \
  --output ./outputs/pokemon/watermarked_images
```

## Diffusion model fine-tuning

For the LoRA experiment, we fine-tune Stable Diffusion v1.5 using the `train_text_to_image_lora.py` script from [Hugging Face Diffusers](https://github.com/huggingface/diffusers).

## Verify a suspect model

Generate Pokémon images from the suspect and reference models. Save the outputs under `./outputs/pokemon/suspect_generated` and `./outputs/pokemon/reference_generated`. Score both sets with the checkpoint used for injection, then compare the score files.

```bash
python -m radiolatent score --input ./outputs/pokemon/suspect_generated \
  --weights ./outputs/pokemon/adapted.safetensors \
  --output ./outputs/pokemon/suspect.csv
python -m radiolatent score --input ./outputs/pokemon/reference_generated \
  --weights ./outputs/pokemon/adapted.safetensors \
  --output ./outputs/pokemon/reference.csv
python -m radiolatent verify \
  --suspect-scores ./outputs/pokemon/suspect.csv \
  --reference-scores ./outputs/pokemon/reference.csv \
  --output ./outputs/pokemon/verification.json
```

## Acknowledgments

The watermark U-Net architecture follows https://arxiv.org/abs/2404.00230.

The differentiable JPEG augmentation is based on DiffJPEG. [DiffJPEG MIT license](radiolatent/jpeg.py)

## License

The RadioLatent code, documentation, and pretrained checkpoint are released under the MIT License. [Project license](LICENSE)
