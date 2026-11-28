
import time
import torch

from transformers import AutoProcessor, AutoModelForCausalLM

from perception.models.base import (
    VisionModel,
    Detection,
    PerceptionResult
)


MODEL_NAME = "microsoft/Florence-2-base-ft"


class Florence2Model(VisionModel):

    def __init__(self):
        print("Loading Florence-2...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.float16 if self.device == "cuda" else torch.float32
        )

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        self.processor = AutoProcessor.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=self.dtype,
            attn_implementation="eager"
        ).to(self.device)

        self.model.eval()

        print("Florence-2 ready.")

    def _run_task(self, image, task, text_input=None):

        prompt = task

        if text_input:
            prompt += text_input.strip()

        print(f"\nFlorence task: {task}")
        print(f"Florence prompt: {prompt}")

        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: (
                value.to(device=self.device, dtype=self.dtype)
                if key == "pixel_values"
                else value.to(self.device)
            ) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            is_detection = task in {
                "<OPEN_VOCABULARY_DETECTION>",
                "<OD>"
            }
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=256 if is_detection else 1024,
                num_beams=2 if is_detection else 3,
                do_sample=False
            )

        generated_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=False
        )[0]

        print("\nFlorence raw output:")
        print(generated_text)

        parsed = self.processor.post_process_generation(
            generated_text,
            task=task,
            image_size=(image.width, image.height)
        )

        print("\nFlorence parsed output:")
        print(parsed)

        if isinstance(parsed, dict):
            return parsed.get(task, parsed)

        return parsed

    def detect(self, image, query=None):

        start = time.monotonic()

        if query:
            task = "<OPEN_VOCABULARY_DETECTION>"

            result = self._run_task(
                image,
                task,
                text_input=query
            )

        else:
            task = "<OD>"
            result = self._run_task(image, task)

        detections = []

        if not isinstance(result, dict):
            print("Florence returned an unexpected output type.")

            return PerceptionResult(
                detections=[],
                query=query,
                timestamp=time.monotonic(),
                model="Florence-2"
            )

        boxes = result.get("bboxes", [])
        labels = result.get("bboxes_labels", result.get("labels", []))

        print(f"Florence boxes found: {len(boxes)}")
        print(f"Florence labels found: {len(labels)}")

        if len(boxes) != len(labels):
            print("WARNING: Box and label counts do not match.")

        for box, label in zip(boxes, labels):

            if len(box) != 4:
                continue

            x1, y1, x2, y2 = box

            x1 = max(0, min(int(x1), image.width))
            y1 = max(0, min(int(y1), image.height))
            x2 = max(0, min(int(x2), image.width))
            y2 = max(0, min(int(y2), image.height))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                Detection(
                    label=str(label),
                    confidence=1.0,
                    box=[x1, y1, x2, y2],
                    center=[
                        (x1 + x2) // 2,
                        (y1 + y2) // 2
                    ],
                    source="florence2"
                )
            )

        elapsed = time.monotonic() - start

        print(
            f"Florence completed in {elapsed:.2f} seconds. "
            f"Detections: {len(detections)}"
        )

        return PerceptionResult(
            detections=detections,
            query=query,
            timestamp=time.monotonic(),
            model="Florence-2"
        )

    def describe(self, image):

        result = self._run_task(
            image,
            "<DETAILED_CAPTION>"
        )

        if isinstance(result, dict):
            return result.get(
                "<DETAILED_CAPTION>",
                str(result)
            )

        return str(result)
