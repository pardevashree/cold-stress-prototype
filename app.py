import gradio as gr

from coldstress.predictor import predict


# Create the Gradio interface
demo = gr.Interface(
    fn=predict,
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
    outputs=gr.JSON(label="Prediction Results"),
    title="Cold Stress Feasibility Prototype",
    description="Predict cold sensation using wearable sensor measurements.",
)


if __name__ == "__main__":
    demo.launch()