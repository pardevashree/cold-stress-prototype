import gradio as gr

from coldstress.predictor import predict


# Visualize the predicted probability and decision threshold.
def create_probability_bar(probability, threshold):
    percentage = probability * 100
    threshold_percentage = threshold * 100

    return f"""
    <div style="padding: 15px;">
        <div style="position: relative;
                    background: #d1d5db;
                    height: 24px;
                    border-radius: 8px;">

            <div style="width: {percentage}%;
                        height: 100%;
                        background: #548bc4;
                        border-radius: 8px;">
            </div>

            <div style="position: absolute;
                        left: {threshold_percentage}%;
                        top: -5px;
                        height: 34px;
                        border-left: 3px dashed #64748b;">
            </div>
        </div>

        <div style="display: flex;
                    justify-content: space-between;
                    margin-top: 10px;">
            <span>0%</span>
            <span>100%</span>
        </div>

        <p>Decision threshold: {threshold_percentage:.0f}%</p>
    </div>
    """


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
            create_probability_bar(
                result["cold_probability"],
                result["threshold"],
            ),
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

    with gr.Accordion("How to use", open=False):
        gr.Markdown(
            """
            1. Enter the average sensor measurements for the previous 5 and 60 minutes.
            2. Leave unavailable measurements blank.
            3. Click **Predict Cold Sensation**.
            4. Use **Load Example** to try sample measurements.
            5. Use **Clear All** to reset the application.

            Missing measurements may affect the prediction.
            """
        )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 5-Minute Readings")

            hr_5 = gr.Textbox(
                label="Mean Heart Rate (bpm)",
                placeholder="Enter heart rate",
                value="",
            )
            wrist_5 = gr.Textbox(
                label="Mean Wrist Skin Temperature (°C)",
                placeholder="Enter temperature",
                value="",
            )
            ankle_5 = gr.Textbox(
                label="Mean Ankle Skin Temperature (°C)",
                placeholder="Enter temperature",
                value="",
            )
            pant_5 = gr.Textbox(
                label="Mean Lower-Leg Air Temperature (°C)",
                placeholder="Enter temperature",
                value="",
            )

        with gr.Column():
            gr.Markdown("### 60-Minute Readings")

            hr_60 = gr.Textbox(
                label="Mean Heart Rate (bpm)",
                placeholder="Enter heart rate",
                value="",
            )
            wrist_60 = gr.Textbox(
                label="Mean Wrist Skin Temperature (°C)",
                placeholder="Enter temperature",
                value="",
            )
            ankle_60 = gr.Textbox(
                label="Mean Ankle Skin Temperature (°C)",
                placeholder="Enter temperature",
                value="",
            )
            pant_60 = gr.Textbox(
                label="Mean Lower-Leg Air Temperature (°C)",
                placeholder="Enter temperature",
                value="",
            )
    # Application controls.
    with gr.Row():
        example_button = gr.Button("Load Example")
        clear_button = gr.Button("Clear All")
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

    # Display the probability visualization.
    probability_bar = gr.HTML()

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

    sensor_inputs = [
        hr_5,
        wrist_5,
        ankle_5,
        pant_5,
        hr_60,
        wrist_60,
        ankle_60,
        pant_60,
    ]

    prediction_outputs = [
        probability,
        prediction,
        threshold,
        model_version,
        available,
        probability_bar,
    ]

    # Load sample sensor measurements.
    example_button.click(
        fn=lambda: ["72", "32", "30", "25", "78", "29", "27", "22"] + [""] * 6,
        inputs=None,
        outputs=sensor_inputs + prediction_outputs,
    )

    # Clear all measurements and prediction results.
    clear_button.click(
        fn=lambda: [""] * 14,
        inputs=None,
        outputs=sensor_inputs + prediction_outputs,
    )

    # Connect the prediction button to the backend.
    predict_button.click(
        fn=run_prediction,
        inputs=sensor_inputs,
        outputs=prediction_outputs,
    )


if __name__ == "__main__":
    demo.launch()
