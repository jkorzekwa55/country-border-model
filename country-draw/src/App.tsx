import React, { useRef, useState, useEffect } from 'react'
import './App.css'
import * as tf from "@tensorflow/tfjs";
import { CLASS_NAMES } from './classes';

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement|null>(null);
  const ctxRef = useRef<CanvasRenderingContext2D | null>(null);
  const [model, setModel] = useState<tf.GraphModel | null>(null);
  const [drawing, setDrawing] = useState<boolean>(false);
  const [predictions, setPredictions] = useState<{class: string, prob: number}[]>([]);

  useEffect(() => {
    const loadModel = async () => {
      try{
        const model = await tf.loadGraphModel('model/model.json');
        setModel(model);
        console.log("Model loaded successfully");
      }catch (error){
        console.error("Error loading model:", error);
      }
    };
    loadModel();
    
    if (canvasRef.current) {
      const canvas = canvasRef.current;
      canvas.width = 400;
      canvas.height = 400;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.strokeStyle = "black";
        ctxRef.current = ctx;

        ctx.fillStyle = "white";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }
    }
  }, [])

  const startDrawing = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!ctxRef.current) return;
    ctxRef.current.beginPath();
    ctxRef.current.moveTo(e.nativeEvent.offsetX, e.nativeEvent.offsetY);
    setDrawing(true);
  };

  const draw = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!drawing || !ctxRef.current) return;
    ctxRef.current.lineTo(e.nativeEvent.offsetX, e.nativeEvent.offsetY);
    ctxRef.current.stroke();
  };

  const stopDrawing = () => {
    if (!ctxRef.current) return;
    ctxRef.current.closePath();
    setDrawing(false);
  };

  const clearCanvas = () => {
    if (!ctxRef.current || !canvasRef.current) return;
    ctxRef.current.fillStyle = "white";
    ctxRef.current.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    setPredictions([]);
  }

  const handlePredict = async () => {
    if (!model || !canvasRef.current) return;
    // 1. Get image from canvas
    const imgTensor = tf.browser.fromPixels(canvasRef.current);

    // 2. Resize to match training input size
    let input = tf.image.resizeBilinear(imgTensor, [224, 224]);

    // 3. Normalize to [0, 1]
    input = input.toFloat().div(tf.scalar(255));

    // 4. Add batch dimension [1, 256, 256, 3]
    input = input.expandDims(0);

    // 5. Run inference
    const prediction = model.predict(input) as tf.Tensor;

    // 6. Get result as array
    const data = await prediction.data();

    const probs = Array.from(data).map((p, i) => ({
      class: CLASS_NAMES[i],
      prob: p
    }));

    const top5 = probs.sort((a, b) => b.prob - a.prob).slice(0, 5);

    // setPredictions(top5.map(p => `${p.class}: ${(p.prob * 100).toFixed(2)}%`));
    setPredictions(top5.map(p => ({class: p.class, prob: +(p.prob * 100).toFixed(2)})));
    console.log(top5)
    prediction.dispose();
    input.dispose();
    imgTensor.dispose();
  }

  return (
    <div className="container">
      <section className="canvas-section">
        <h1 className="title">Country Border Drawing App</h1>
        <canvas
          ref={canvasRef}
          onMouseDown={startDrawing}
          onMouseMove={draw}
          onMouseUp={stopDrawing}
          onMouseLeave={stopDrawing}
          className="canvas"
        />
        <section className="btn-section">
          <button onClick={handlePredict} className="button">
            Predict
          </button>
          <button onClick={clearCanvas} className="button">
            Clear
          </button>
        </section>
      </section>
      {predictions.length > 0 && (
        <section className="predictions-section">
          <h2 className="predictions-title">Predictions:</h2>
          <ul className="predictions-list">
            {predictions.map((pred, index) => (
              <li key={index} className="prediction-item">
                <div className="prediction-bar" style={{ width: `${pred.prob}%` }} />
                <span className='prediction-text' >{`${pred.class}: ${pred.prob}%`}</span>
                </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
