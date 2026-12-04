"""Curated creative style and quality presets for IA-Local-Community v1.0."""
from __future__ import annotations

from typing import Any

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "cinematic": {
        "id": "cinematic",
        "name_pt": "Cinematográfico",
        "name_en": "Cinematic Film",
        "description_pt": "Iluminação dramática, lente anamórfica 35mm e contraste de cinema.",
        "description_en": "Dramatic lighting, 35mm anamorphic lens feel, and filmic contrast.",
        "prompt_suffix": "cinematic film still, 35mm lens, dramatic volumetric lighting, shallow depth of field, rich color grading, highly detailed",
        "negative_prompt": "lowres, blurry, cartoon, flat lighting, watermark, text, oversaturated, deformed",
        "cfg": 6.5,
        "steps": 24,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "aspect": "16:9",
    },
    "photoreal": {
        "id": "photoreal",
        "name_pt": "Fotorrealista",
        "name_en": "Photorealistic",
        "description_pt": "Fotografia natural com textura realista de pele, materiais e luz ambiente.",
        "description_en": "Natural photography with realistic material textures and balanced ambient light.",
        "prompt_suffix": "natural raw photograph, 50mm f/1.8, realistic textures, natural daylight, sharp focus, authentic details",
        "negative_prompt": "cgi, 3d render, plastic skin, airbrushed, blurry, watermark, text, extra limbs, distorted",
        "cfg": 6.0,
        "steps": 25,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "aspect": "3:2",
    },
    "anime": {
        "id": "anime",
        "name_pt": "Anime / Ilustração",
        "name_en": "Anime Illustration",
        "description_pt": "Traço limpo de estúdio, cores vibrantes e sombreamento cel detalhado.",
        "description_en": "Clean studio lineart, vibrant colors, and detailed cel shading.",
        "prompt_suffix": "high quality anime key visual, crisp clean lineart, vibrant lighting, expressive composition, detailed background",
        "negative_prompt": "3d render, photo, blurry, muddy colors, watermark, text, bad anatomy, extra fingers",
        "cfg": 7.0,
        "steps": 24,
        "sampler": "euler_ancestral",
        "scheduler": "normal",
        "aspect": "16:9",
    },
    "concept-art": {
        "id": "concept-art",
        "name_pt": "Concept Art",
        "name_en": "Concept Art",
        "description_pt": "Pintura digital atmosférica para cenários, jogos e mundos de ficção.",
        "description_en": "Atmospheric digital painting for environments, games, and worldbuilding.",
        "prompt_suffix": "digital concept art, painterly brushwork, epic atmospheric perspective, rim lighting, rich environment detail",
        "negative_prompt": "photo snapshot, flat, low detail, blurry, watermark, text, frame border",
        "cfg": 7.0,
        "steps": 26,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "aspect": "16:9",
    },
    "product-studio": {
        "id": "product-studio",
        "name_pt": "Estúdio de Produto",
        "name_en": "Product Studio",
        "description_pt": "Fundo limpo, softbox comercial e nitidez máxima para objetos e protótipos.",
        "description_en": "Clean backdrop, commercial softbox lighting, and crisp macro sharpness.",
        "prompt_suffix": "commercial studio product photography, softbox lighting, clean seamless backdrop, crisp reflections, macro sharpness",
        "negative_prompt": "cluttered background, harsh shadows, noise, blurry, watermark, text, distorted shape",
        "cfg": 6.5,
        "steps": 24,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "aspect": "1:1",
    },
    "isometric-3d": {
        "id": "isometric-3d",
        "name_pt": "Diorama 3D Isométrico",
        "name_en": "Isometric 3D Diorama",
        "description_pt": "Miniatura estilizada em perspectiva isométrica com iluminação suave.",
        "description_en": "Stylized isometric miniature scene with soft global illumination.",
        "prompt_suffix": "isometric 3d diorama, miniature stylized render, soft global illumination, clean geometry, tactile materials, pastel studio light",
        "negative_prompt": "flat 2d, noisy, blurry, photorealistic clutter, watermark, text",
        "cfg": 6.5,
        "steps": 22,
        "sampler": "euler",
        "scheduler": "normal",
        "aspect": "1:1",
    },
    "noir-documentary": {
        "id": "noir-documentary",
        "name_pt": "Documentário Noir / Arquivo",
        "name_en": "Archival Noir",
        "description_pt": "Estética sombria de arquivo histórico com alto contraste e granulação sutil.",
        "description_en": "Moody archival aesthetic with high contrast shadows and subtle film grain.",
        "prompt_suffix": "archival documentary still, moody chiaroscuro lighting, subtle 35mm film grain, muted desaturated tones, deep shadows",
        "negative_prompt": "neon colors, cartoon, anime, cheerful bright pop, glossy 3d, watermark, text",
        "cfg": 6.0,
        "steps": 24,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "aspect": "16:9",
    },
    "watercolor": {
        "id": "watercolor",
        "name_pt": "Aquarela Editorial",
        "name_en": "Editorial Watercolor",
        "description_pt": "Textura de papel algodão, pigmento suave e contornos delicados.",
        "description_en": "Cotton paper texture, soft pigment washes, and delicate ink contours.",
        "prompt_suffix": "editorial watercolor illustration, textured cotton paper, delicate ink outlines, luminous pigment washes, artistic composition",
        "negative_prompt": "3d render, harsh digital neon, photographic lens flare, blurry mess, watermark, text",
        "cfg": 6.5,
        "steps": 22,
        "sampler": "euler_ancestral",
        "scheduler": "normal",
        "aspect": "4:3",
    },
}

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast-draft": {
        "id": "fast-draft",
        "name_pt": "Rascunho Rápido",
        "name_en": "Fast Draft",
        "description_pt": "Menos passos para validar composição e prompt rapidamente.",
        "description_en": "Fewer steps to validate framing and prompts quickly.",
        "steps": 14,
        "cfg": 5.5,
        "sampler": "euler",
        "scheduler": "normal",
    },
    "balanced": {
        "id": "balanced",
        "name_pt": "Equilibrado (Padrão)",
        "name_en": "Balanced (Default)",
        "description_pt": "Melhor equilíbrio entre nitidez e tempo em GPUs de 6 a 12 GB.",
        "description_en": "Best speed-to-quality ratio for 6-12 GB GPUs.",
        "steps": 22,
        "cfg": 6.5,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
    },
    "high-detail": {
        "id": "high-detail",
        "name_pt": "Alta Definição",
        "name_en": "High Detail",
        "description_pt": "Mais passos de refinamento e VAE em blocos para máxima nitidez.",
        "description_en": "Higher step count with tiled VAE enabled for peak detail.",
        "steps": 32,
        "cfg": 7.0,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "tiled_vae": True,
    },
}


def list_presets() -> dict[str, list[dict[str, Any]]]:
    return {
        "styles": list(STYLE_PRESETS.values()),
        "qualities": list(QUALITY_PRESETS.values()),
    }


def _merge_phrases(base: str, extra: str) -> str:
    left = (base or "").strip().rstrip(",")
    right = (extra or "").strip()
    if not right:
        return left
    if not left:
        return right
    if right.lower() in left.lower():
        return left
    return f"{left}, {right}"


def apply_preset(
    prompt: str,
    negative: str = "",
    *,
    style: str | None = None,
    quality: str | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    aspect: str | None = None,
    tiled_vae: bool | None = None,
) -> dict[str, Any]:
    """Combine style and quality presets without overriding explicit user parameters."""
    style_key = (style or "").strip().lower()
    quality_key = (quality or "").strip().lower()
    style_obj = STYLE_PRESETS.get(style_key) if style_key else None
    quality_obj = QUALITY_PRESETS.get(quality_key) if quality_key else None
    if style_key and style_obj is None:
        raise ValueError(f"Unknown style preset '{style}'. Available: {', '.join(sorted(STYLE_PRESETS))}")
    if quality_key and quality_obj is None:
        raise ValueError(f"Unknown quality preset '{quality}'. Available: {', '.join(sorted(QUALITY_PRESETS))}")

    out_prompt = prompt.strip()
    out_negative = negative.strip()
    out_steps = 20
    out_cfg = 6.0
    out_sampler = "euler"
    out_scheduler = "normal"
    out_aspect = "1:1"
    out_tiled = False

    if style_obj:
        out_prompt = _merge_phrases(out_prompt, style_obj["prompt_suffix"])
        out_negative = _merge_phrases(out_negative, style_obj["negative_prompt"])
        out_steps = int(style_obj["steps"])
        out_cfg = float(style_obj["cfg"])
        out_sampler = str(style_obj["sampler"])
        out_scheduler = str(style_obj["scheduler"])
        out_aspect = str(style_obj["aspect"])

    if quality_obj:
        out_steps = int(quality_obj["steps"])
        out_cfg = float(quality_obj["cfg"])
        out_sampler = str(quality_obj["sampler"])
        out_scheduler = str(quality_obj["scheduler"])
        if quality_obj.get("tiled_vae"):
            out_tiled = True

    if steps is not None:
        out_steps = int(steps)
    if cfg is not None:
        out_cfg = float(cfg)
    if sampler is not None:
        out_sampler = str(sampler)
    if scheduler is not None:
        out_scheduler = str(scheduler)
    if aspect is not None:
        out_aspect = str(aspect)
    if tiled_vae is not None:
        out_tiled = bool(tiled_vae)

    return {
        "prompt": out_prompt,
        "negative": out_negative,
        "steps": out_steps,
        "cfg": out_cfg,
        "sampler": out_sampler,
        "scheduler": out_scheduler,
        "aspect": out_aspect,
        "tiled_vae": out_tiled,
        "style": style_key or None,
        "quality": quality_key or None,
    }
