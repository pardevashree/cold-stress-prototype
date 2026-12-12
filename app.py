import gradio as gr

from coldstress.predictor import predict

# Run prediction, format results, and handle errors.


def run_prediction(*inputs):
    try:
        result = predict(*inputs)

        return (
            f"{result['cold_probability']:.2%}",
            result["prediction"],
            f"{result['threshold']:.0%}",
            result["model_version"],
            f"{8 - result['missing_inputs']} / 8",
        )

    except FileNotFoundError:
        raise gr.Error(
            "The selected model is unavailable. Please contact the application administrator."
        )

    except ValueError as exc:
        raise gr.Error(str(exc))

    except Exception:
        raise gr.Error("Prediction failed. Please try again or contact support.")


# Build the application layout.
with gr.Blocks() as demo:
    gr.Markdown(
        """
        # Cold Stress Feasibility Prototype
        ### Wearable Sensor-Based Cold Sensation Prediction

        Estimate cold sensation using wearable sensor measurements.
        """
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 5-Minute Readings")

            hr_5 = gr.Number(label="Heart Rate", value=None)
            wrist_5 = gr.Number(label="Wrist Temperature", value=None)
            ankle_5 = gr.Number(label="Ankle Temperature", value=None)
            pant_5 = gr.Number(label="Pant Temperature", value=None)

        with gr.Column():
            gr.Markdown("### 60-Minute Readings")

            hr_60 = gr.Number(label="Heart Rate", value=None)
            wrist_60 = gr.Number(label="Wrist Temperature", value=None)
            ankle_60 = gr.Number(label="Ankle Temperature", value=None)
            pant_60 = gr.Number(label="Pant Temperature", value=None)

    predict_button = gr.Button(
        "Predict Cold Sensation",
        variant="primary",
    )

    gr.Markdown("## Prediction Results")

    with gr.Row():
        probability = gr.Textbox(
            label="Cold Probability",
            interactive=False,
        )
        prediction = gr.Textbox(
            label="Predicted Sensation",
            interactive=False,
        )

    with gr.Row():
        threshold = gr.Textbox(
            label="Decision Threshold",
            interactive=False,
        )
        model_version = gr.Textbox(
            label="Model Version",
            interactive=False,
        )
        available = gr.Textbox(
            label="Available Measurements",
            interactive=False,
        )

    gr.Markdown(
        """
        ---
        **Research Disclaimer**

        This application is a research feasibility prototype.
        It is not suitable for medical or occupational
        safety decisions.
        """
    )

    predict_button.click(
        fn=run_prediction,
        inputs=[
            hr_5,
            wrist_5,
            ankle_5,
            pant_5,
            hr_60,
            wrist_60,
            ankle_60,
            pant_60,
        ],
        outputs=[
            probability,
            prediction,
            threshold,
            model_version,
            available,
        ],
    )


if __name__ == "__main__":
    demo.launch()
