from __future__ import annotations

from ..schemas import DatasetGuidance, ViewTemplate


COMMON_EDIT_PREFIX = (
    "edit the reference image into a new anime character training image of the same character, "
    "use the reference image only for character identity, preserve the same face, hairstyle, outfit, colors, and accessories, "
    "follow the requested pose, body orientation, and framing instead of copying the original composition"
)

COMMON_STYLE_HINT = (
    "pure white background, centered composition, clean studio lighting, sharp linework, clear costume details, "
    "clean silhouette, no props, no scenery, high clarity, training-image quality"
)


def _template_prompt(target: str) -> str:
    return f"{COMMON_EDIT_PREFIX}, {target}, {COMMON_STYLE_HINT}"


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
            prompt=_template_prompt("front full-body standing pose, facing viewer, both feet fully visible"),
        ),
        ViewTemplate(
            id="left_side_full_body",
            label="左侧全身",
            category="core",
            shot_type="full_body",
            prompt=_template_prompt("strict left side full-body standing pose, rotate the whole body into left profile, both feet fully visible"),
        ),
        ViewTemplate(
            id="right_side_full_body",
            label="右侧全身",
            category="core",
            shot_type="full_body",
            prompt=_template_prompt("strict right side full-body standing pose, rotate the whole body into right profile, both feet fully visible"),
        ),
        ViewTemplate(
            id="back_full_body",
            label="背面全身",
            category="core",
            shot_type="full_body",
            prompt=_template_prompt("strict back full-body standing pose, show the back of the head and the back of the outfit, both feet fully visible"),
        ),
        ViewTemplate(
            id="front_three_quarter",
            label="正面 3/4 全身",
            category="core",
            shot_type="full_body",
            prompt=_template_prompt("front-left three-quarter full-body standing pose, torso and face turned about 45 degrees, both feet fully visible"),
        ),
        ViewTemplate(
            id="back_three_quarter",
            label="背面 3/4 全身",
            category="core",
            shot_type="full_body",
            prompt=_template_prompt("back-right three-quarter full-body standing pose, body mostly facing away, both feet fully visible"),
        ),
        ViewTemplate(
            id="front_upper_body",
            label="正面上半身",
            category="core",
            shot_type="upper_body",
            prompt=_template_prompt("front upper-body portrait, chest-up, facing viewer"),
        ),
        ViewTemplate(
            id="three_quarter_upper_body",
            label="3/4 上半身",
            category="core",
            shot_type="upper_body",
            prompt=_template_prompt("three-quarter upper-body portrait, chest-up, slight head tilt"),
        ),

        # ── Pose variations (6) ───────────────────────────────────────
        ViewTemplate(
            id="dynamic_full_body",
            label="动态全身",
            category="pose",
            shot_type="full_body",
            prompt=_template_prompt("dynamic full-body pose with clearly different limb placement and a readable silhouette, both feet fully visible"),
        ),
        ViewTemplate(
            id="sitting_full_body",
            label="坐姿全身",
            category="pose",
            shot_type="full_body",
            prompt=_template_prompt("seated full-body pose on an invisible chair, relaxed posture, both feet visible"),
        ),
        ViewTemplate(
            id="walking_full_body",
            label="行走姿势",
            category="pose",
            shot_type="full_body",
            prompt=_template_prompt("walking full-body pose, natural mid-stride gait, one foot forward, both feet visible"),
        ),
        ViewTemplate(
            id="action_pose",
            label="动作姿势",
            category="pose",
            shot_type="full_body",
            prompt=_template_prompt("action stance full-body, combat-ready or athletic pose, dynamic limb placement, both feet visible"),
        ),
        ViewTemplate(
            id="looking_back",
            label="回头看",
            category="pose",
            shot_type="full_body",
            prompt=_template_prompt("looking-back full-body pose, body mostly facing away while the head turns over the shoulder toward the viewer, both feet visible"),
        ),
        ViewTemplate(
            id="leaning_pose",
            label="倚靠姿势",
            category="pose",
            shot_type="full_body",
            prompt=_template_prompt("casual leaning full-body pose, relaxed stance with clear body tilt and weight shift, both feet visible"),
        ),

        # ── Close-ups (4) ─────────────────────────────────────────────
        ViewTemplate(
            id="front_face_close_up",
            label="正面面部特写",
            category="close_up",
            shot_type="close_up",
            prompt=_template_prompt("front face close-up portrait, head and shoulders, strong emphasis on the eyes and facial features"),
        ),
        ViewTemplate(
            id="three_quarter_face",
            label="3/4 面部特写",
            category="close_up",
            shot_type="close_up",
            prompt=_template_prompt("three-quarter face close-up portrait, head and shoulders"),
        ),
        ViewTemplate(
            id="profile_face",
            label="侧面轮廓特写",
            category="close_up",
            shot_type="close_up",
            prompt=_template_prompt("side profile face close-up portrait, showing the nose bridge, jawline, and ear clearly"),
        ),
        ViewTemplate(
            id="back_upper_body",
            label="背面上半身",
            category="close_up",
            shot_type="upper_body",
            prompt=_template_prompt("back upper-body portrait showing the hair, back of the head, and rear costume details"),
        ),

        # ── Expression variations (3) ──────────────────────────────────
        ViewTemplate(
            id="smile_upper_body",
            label="微笑上半身",
            category="expression",
            shot_type="upper_body",
            prompt=_template_prompt("front upper-body portrait with a warm gentle smile"),
        ),
        ViewTemplate(
            id="serious_upper_body",
            label="严肃上半身",
            category="expression",
            shot_type="upper_body",
            prompt=_template_prompt("front upper-body portrait with a serious cool expression"),
        ),
        ViewTemplate(
            id="surprised_upper_body",
            label="惊讶上半身",
            category="expression",
            shot_type="upper_body",
            prompt=_template_prompt("front upper-body portrait with a surprised expression and wide eyes"),
        ),

        # ── Detail shots (3) ──────────────────────────────────────────
        ViewTemplate(
            id="outfit_detail_front",
            label="服装正面细节",
            category="detail",
            shot_type="detail",
            prompt=_template_prompt("close-up detail shot of the upper torso and costume, showing fabric texture, buttons, and accessories"),
        ),
        ViewTemplate(
            id="hair_accessory_detail",
            label="发型/头饰细节",
            category="detail",
            shot_type="close_up",
            prompt=_template_prompt("close-up of the hair and head accessories, showing hairstyle details, hair ornaments, and ribbons"),
        ),
        ViewTemplate(
            id="hand_close_up",
            label="手部特写",
            category="detail",
            shot_type="detail",
            prompt=_template_prompt("close-up of the hands, showing gloves, rings, bracelets, or bare-hand details, with five fingers clearly visible"),
        ),
    ]
