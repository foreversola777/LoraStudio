from __future__ import annotations

from ..schemas import DatasetGuidance, ViewTemplate


COMMON_PREFIX = (
    "same character as the reference image, anime character sheet, pure white background, centered composition, "
    "clean studio lighting, sharp linework, clear costume details, clean silhouette, no props, no scenery, "
    "high clarity, training-image quality"
)

COMMON_NEGATIVE_HINT = (
    "Avoid busy background, gradient background, scenery, props, extra people, floor shadow, text, watermark, logo, "
    "cropped feet, cropped head, extreme close-up, motion blur, extra limbs, extra fingers."
)


def dataset_guidance() -> DatasetGuidance:
    return DatasetGuidance(
        rationale=(
            "Qwen-Image-Edit-2511 is reference-driven and can generate new viewpoints, but a six-image pack is usually too brittle for "
            "stable character-LoRA prompting. This studio therefore treats 6 as a smoke-test only, 12 as the lowest practical target, "
            "20 as the default recommendation, and about 28 as the preferred range when back-view, accessories, and upper-body fidelity matter."
        ),
        source_notes=[
            "Official Qwen Image Edit docs show a reference-image editing workflow, not a pure text-only generation flow.",
            "Official Diffusers docs show image and multi-image inputs for Qwen image edit pipelines.",
            "DreamBooth official docs show that a few images can work, but they do not claim that such a tiny set is optimal for a clean anime character LoRA.",
            "The image-count targets above are implementation defaults chosen for stability in this project.",
        ],
    )


def view_templates() -> list[ViewTemplate]:
    return [
        # ── Core standing angles (8) ───────────────────────────────────
        ViewTemplate(
            id="front_full_body",
            label="正面全身",
            category="core",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, front full-body standing pose, facing viewer, both feet fully visible. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="left_side_full_body",
            label="左侧全身",
            category="core",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, strict left side full-body standing pose, both feet fully visible. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="right_side_full_body",
            label="右侧全身",
            category="core",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, strict right side full-body standing pose, both feet fully visible. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="back_full_body",
            label="背面全身",
            category="core",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, strict back full-body standing pose, both feet fully visible. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="front_three_quarter",
            label="正面 3/4 全身",
            category="core",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, front-left three-quarter full-body standing pose, both feet fully visible. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="back_three_quarter",
            label="背面 3/4 全身",
            category="core",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, back-right three-quarter full-body standing pose, both feet fully visible. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="front_upper_body",
            label="正面上半身",
            category="core",
            shot_type="upper_body",
            prompt=f"{COMMON_PREFIX}, front upper-body portrait, chest-up, facing viewer, same facial features and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="three_quarter_upper_body",
            label="3/4 上半身",
            category="core",
            shot_type="upper_body",
            prompt=f"{COMMON_PREFIX}, three-quarter upper-body portrait, chest-up, slight head tilt, same facial features and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),

        # ── Pose variations (6) ───────────────────────────────────────
        ViewTemplate(
            id="dynamic_full_body",
            label="动态全身",
            category="pose",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, dynamic full-body pose, readable silhouette, both feet fully visible, same outfit and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="sitting_full_body",
            label="坐姿全身",
            category="pose",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, seated full-body pose on invisible chair, relaxed posture, both feet visible, same outfit and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="walking_full_body",
            label="行走姿势",
            category="pose",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, walking pose full-body, mid-stride natural gait, both feet visible, same outfit and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="action_pose",
            label="动作姿势",
            category="pose",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, action stance full-body, combat-ready or athletic pose, clear readable silhouette, both feet visible, same outfit. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="looking_back",
            label="回头看",
            category="pose",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, looking-back full-body pose, character turns head over shoulder to face viewer, both feet visible, same outfit. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="leaning_pose",
            label="倚靠姿势",
            category="pose",
            shot_type="full_body",
            prompt=f"{COMMON_PREFIX}, casual leaning full-body pose, relaxed stance with slight body tilt, both feet visible, same outfit. {COMMON_NEGATIVE_HINT}",
        ),

        # ── Close-ups (4) ─────────────────────────────────────────────
        ViewTemplate(
            id="front_face_close_up",
            label="正面面部特写",
            category="close_up",
            shot_type="close_up",
            prompt=f"{COMMON_PREFIX}, front face close-up portrait, head and shoulders, eyes and facial features emphasis, same hairstyle and eye color. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="three_quarter_face",
            label="3/4 面部特写",
            category="close_up",
            shot_type="close_up",
            prompt=f"{COMMON_PREFIX}, three-quarter face close-up portrait, head and shoulders, same facial features, hairstyle and eye color. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="profile_face",
            label="侧面轮廓特写",
            category="close_up",
            shot_type="close_up",
            prompt=f"{COMMON_PREFIX}, side profile face close-up portrait, showing nose bridge, jawline, ear, same hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="back_upper_body",
            label="背面上半身",
            category="close_up",
            shot_type="upper_body",
            prompt=f"{COMMON_PREFIX}, back upper-body portrait showing hair, back of head, and rear costume details, same hairstyle. {COMMON_NEGATIVE_HINT}",
        ),

        # ── Expression variations (3) ──────────────────────────────────
        ViewTemplate(
            id="smile_upper_body",
            label="微笑上半身",
            category="expression",
            shot_type="upper_body",
            prompt=f"{COMMON_PREFIX}, front upper-body portrait with warm gentle smile, same facial features and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="serious_upper_body",
            label="严肃上半身",
            category="expression",
            shot_type="upper_body",
            prompt=f"{COMMON_PREFIX}, front upper-body portrait with serious cool expression, same facial features and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="surprised_upper_body",
            label="惊讶上半身",
            category="expression",
            shot_type="upper_body",
            prompt=f"{COMMON_PREFIX}, front upper-body portrait with surprised expression, wide eyes, same facial features and hairstyle. {COMMON_NEGATIVE_HINT}",
        ),

        # ── Detail shots (3) ──────────────────────────────────────────
        ViewTemplate(
            id="outfit_detail_front",
            label="服装正面细节",
            category="detail",
            shot_type="detail",
            prompt=f"{COMMON_PREFIX}, close-up detail shot of upper torso and costume, showing fabric texture, buttons, accessories, same outfit. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="hair_accessory_detail",
            label="发型/头饰细节",
            category="detail",
            shot_type="close_up",
            prompt=f"{COMMON_PREFIX}, close-up of hair and head accessories, showing hairstyle details, hair ornaments, ribbons, same character. {COMMON_NEGATIVE_HINT}",
        ),
        ViewTemplate(
            id="hand_close_up",
            label="手部特写",
            category="detail",
            shot_type="detail",
            prompt=f"{COMMON_PREFIX}, close-up of hands, showing gloves, rings, bracelets, or bare hand details, five fingers clearly visible. {COMMON_NEGATIVE_HINT}",
        ),
    ]
