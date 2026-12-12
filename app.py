import gradio as gr

from coldstress.predictor import predict


# Handle prediction errors and display clear messages.
# Run prediction and format results for the user.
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


# Create the Gradio interface
demo = gr.Interface(
    fn=run_prediction,
    inputs=[
        gr.Number(label="5-minute Heart Rate"),
        gr.Number(label="5-minute Wrist Temperature"),
        gr.Number(label="5-minute Ankle Temperature"),
        gr.Number(label="5-minute Pant Temperature"),
        gr.Number(label="60-minute Heart Rate"),
        gr.Number(label="60-minute Wrist Temperature"),
        gr.Number(label="60-minute Ankle Temperature"),
        gr.Number(label="60-minute Pant Temperature"),
    ],
    outputs=[
        gr.Textbox(label="Cold Probability", interactive=False),
        gr.Textbox(label="Predicted Sensation", interactive=False),
        gr.Textbox(label="Decision Threshold", interactive=False),
        gr.Textbox(label="Model Version", interactive=False),
        gr.Textbox(label="Available Measurements", interactive=False),
    ],
    title="Cold Stress Feasibility Prototype",
    description="Predict cold sensation using wearable sensor measurements.",
)


if __name__ == "__main__":
    demo.launch()
