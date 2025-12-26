"use strict";

// Configuration constants
const MODEL_PATH = "model.onnx"; // place your ONNX model next to index.html
// You can change these two values to match your ONNX model input size (H x W).
// Example: 192 x 320, 384 x 640, etc.
const MODEL_INPUT_HEIGHT = 384;
const MODEL_INPUT_WIDTH = 640;

// No normalization: the original model uses raw image values.
// We only scale pixels to [0, 1] before feeding them to the model.

/**
 * Utility: simple DOM helpers (kept tiny to respect SOLID)
 */
class DomStatus {
  constructor() {
    this.modelStatusEl = document.getElementById("modelStatus");
    this.sourceStatusEl = document.getElementById("sourceStatus");
    this.perfStatusEl = document.getElementById("perfStatus");
    this.errorEl = document.getElementById("errorMessage");
  }

  setModelStatus(text, state) {
    this.modelStatusEl.textContent = text;
    this.modelStatusEl.classList.remove("status-loading", "status-ok", "status-error");
    if (state) {
      this.modelStatusEl.classList.add(`status-${state}`);
    }
  }

  setSourceStatus(text) {
    this.sourceStatusEl.textContent = text;
  }

  setPerfStatus(text) {
    this.perfStatusEl.textContent = text;
  }

  showError(message) {
    this.errorEl.textContent = message || "";
  }
}

/**
 * ModelService
 * - Loads the ONNX model with ONNX Runtime Web (ort)
 * - Preprocesses ImageData to NCHW float tensor
 * - Runs inference and returns segmentation masks
 */
class ModelService {
  constructor(status) {
    this.status = status;
    this.session = null;
    this.inputName = null;
    this.outputNames = null;
    this.inputHeight = null;
    this.inputWidth = null;
    
    // Reuse canvases for preprocessing to avoid allocation overhead
    this.preprocessOffscreen = null;
    this.preprocessTmp = null;
  }

  async init() {
    try {
      this.status.setModelStatus("Loading model…", "loading");
      this.session = await ort.InferenceSession.create(MODEL_PATH, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });

      const inputName =
        this.session.inputNames && this.session.inputNames.length > 0
          ? this.session.inputNames[0]
          : Object.keys(this.session.inputMetadata)[0];
      this.inputName = inputName;

      // Derive expected spatial dimensions from model metadata (e.g. [1,3,384,640])
      const meta = this.session.inputMetadata
        ? this.session.inputMetadata[this.inputName]
        : null;
      const dims = meta && (meta.dimensions || meta.dims);

      // Prefer explicit configuration, fall back to metadata if not set
      this.inputHeight = MODEL_INPUT_HEIGHT || null;
      this.inputWidth = MODEL_INPUT_WIDTH || null;

      if ((!this.inputHeight || !this.inputWidth) && dims && dims.length >= 4) {
        this.inputHeight = dims[2];
        this.inputWidth = dims[3];
      }

      // Final safety fallback if neither config nor metadata are available
      if (!this.inputHeight || !this.inputWidth) {
        this.inputHeight = 192;
        this.inputWidth = 320;
      }

      this.outputNames = this.session.outputNames || Object.keys(this.session.outputMetadata);

      this.status.setModelStatus("Ready", "ok");
    } catch (err) {
      console.error("Failed to load ONNX model:", err);
      this.status.setModelStatus("Load failed", "error");
      this.status.showError("Unable to load model. Check console for details.");
      throw err;
    }
  }

  get isReady() {
    return !!this.session;
  }

  /**
   * Convert ImageData (RGBA, 0–255) to normalized Float32 NCHW tensor.
   */
  preprocess(imageData) {
    const { width, height } = imageData;

    const targetH = this.inputHeight;
    const targetW = this.inputWidth;

    // Reuse canvases to avoid allocation overhead
    if (!this.preprocessOffscreen || this.preprocessOffscreen.width !== targetW || this.preprocessOffscreen.height !== targetH) {
      this.preprocessOffscreen = document.createElement("canvas");
      this.preprocessOffscreen.width = targetW;
      this.preprocessOffscreen.height = targetH;
    }
    const ctx = this.preprocessOffscreen.getContext("2d", { willReadFrequently: true });

    // Reuse temp canvas if size matches, otherwise create new one
    if (!this.preprocessTmp || this.preprocessTmp.width !== width || this.preprocessTmp.height !== height) {
      this.preprocessTmp = document.createElement("canvas");
      this.preprocessTmp.width = width;
      this.preprocessTmp.height = height;
    }
    const tctx = this.preprocessTmp.getContext("2d", { willReadFrequently: true });
    tctx.putImageData(imageData, 0, 0);

    ctx.drawImage(this.preprocessTmp, 0, 0, width, height, 0, 0, targetW, targetH);
    const resized = ctx.getImageData(0, 0, targetW, targetH);
    const { data: resizedData } = resized;

    const floatData = new Float32Array(3 * targetH * targetW);

    // NCHW: [1, 3, H, W] with simple [0,1] scaling and no mean/std normalization
    const hw = targetH * targetW;
    for (let y = 0; y < targetH; y++) {
      for (let x = 0; x < targetW; x++) {
        const idx = (y * targetW + x) * 4;
        const r = resizedData[idx] / 255;
        const g = resizedData[idx + 1] / 255;
        const b = resizedData[idx + 2] / 255;

        const i = y * targetW + x;
        floatData[i] = r;
        floatData[hw + i] = g;
        floatData[2 * hw + i] = b;
      }
    }

    const tensor = new ort.Tensor("float32", floatData, [1, 3, targetH, targetW]);
    return tensor;
  }

  /**
   * Run inference and produce label masks.
   * Returns { daMask, llMask, width, height }
   * Width/height refer to MODEL_INPUT_SIZE; renderer will handle scaling.
   */
  async predict(imageData) {
    if (!this.session || !this.inputName) {
      throw new Error("Model not initialized");
    }

    const inputTensor = this.preprocess(imageData);
    const feeds = {};
    feeds[this.inputName] = inputTensor;

    const outputs = await this.session.run(feeds);

    // Assume order: [da, ll] and shape [1, C, H, W]
    const outNames = this.outputNames;
    const da = outputs[outNames[0]];
    const ll = outputs[outNames[1]];

    const [n, c, h, w] = da.dims;
    const daMask = this.argmax2d(da.data, c, h, w);
    const llMask = this.argmax2d(ll.data, c, h, w);

    return { daMask, llMask, width: w, height: h };
  }

  /**
   * Compute argmax across channels per pixel.
   */
  argmax2d(data, c, h, w) {
    const mask = new Uint8Array(h * w);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let bestClass = 0;
        let bestScore = -Infinity;
        for (let ch = 0; ch < c; ch++) {
          const idx = ch * h * w + y * w + x;
          const score = data[idx];
          if (score > bestScore) {
            bestScore = score;
            bestClass = ch;
          }
        }
        mask[y * w + x] = bestClass;
      }
    }
    return mask;
  }
}

/**
 * Abstract VideoSource interface
 * - Implementations: FileVideoSource, CameraVideoSource
 */
class VideoSource {
  constructor(videoElement) {
    this.video = videoElement;
  }

  // start(), stop(), getFrame(ctx, canvas) are expected in subclasses
}

class FileVideoSource extends VideoSource {
  constructor(videoElement, file) {
    super(videoElement);
    this.file = file;
    this.url = null;
  }

  async start() {
    if (this.url) {
      URL.revokeObjectURL(this.url);
    }
    // Ensure srcObject is cleared before setting src
    this.video.srcObject = null;
    this.url = URL.createObjectURL(this.file);
    this.video.src = this.url;
    this.video.load(); // Load the new source
    await this.video.play();
  }

  stop() {
    this.video.pause();
    this.video.removeAttribute("src");
    if (this.url) {
      URL.revokeObjectURL(this.url);
      this.url = null;
    }
  }

  getFrame(ctx, canvas) {
    if (this.video.readyState < 2) {
      return null;
    }
    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    
    // Only resize canvas if dimensions changed (avoids expensive resize)
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }
    
    ctx.drawImage(this.video, 0, 0, vw, vh);
    return ctx.getImageData(0, 0, vw, vh);
  }
}

class CameraVideoSource extends VideoSource {
  constructor(videoElement) {
    super(videoElement);
    this.stream = null;
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    this.video.srcObject = this.stream;
    await this.video.play();
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.video.pause();
    this.video.srcObject = null;
  }

  getFrame(ctx, canvas) {
    if (this.video.readyState < 2) {
      return null;
    }
    const vw = this.video.videoWidth;
    const vh = this.video.videoHeight;
    
    // Only resize canvas if dimensions changed (avoids expensive resize)
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }
    
    ctx.drawImage(this.video, 0, 0, vw, vh);
    return ctx.getImageData(0, 0, vw, vh);
  }
}

/**
 * SegmentationRenderer
 * - Blends green (drivable) and red (lane) overlays onto original frame
 */
class SegmentationRenderer {
  constructor(displayCanvas) {
    this.canvas = displayCanvas;
    this.ctx = displayCanvas.getContext("2d");
    
    // Reuse overlay canvas for mask rendering
    this.overlayCanvas = document.createElement("canvas");
    this.overlayCtx = this.overlayCanvas.getContext("2d");
  }

  render(frameImageData, daMask, llMask, maskWidth, maskHeight) {
    if (!frameImageData) return;

    const { width, height, data } = frameImageData;
    
    // Only resize if dimensions changed
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    
    if (this.overlayCanvas.width !== width || this.overlayCanvas.height !== height) {
      this.overlayCanvas.width = width;
      this.overlayCanvas.height = height;
    }

    // Step 1: Draw original frame directly (fast - just one putImageData)
    this.ctx.putImageData(frameImageData, 0, 0);

    // Step 2: Create overlay mask - optimized pixel loop
    // Pre-calculate scale factors to avoid division in loop
    const scaleX = maskWidth / width;
    const scaleY = maskHeight / height;
    const overlayData = this.overlayCtx.createImageData(width, height);
    const overlayPixels = overlayData.data;
    const dataLen = width * height;

    // Optimized: process in chunks, avoid repeated calculations
    for (let i = 0; i < dataLen; i++) {
      const x = i % width;
      const y = (i / width) | 0; // Bitwise floor is faster
      const mx = (x * scaleX) | 0;
      const my = (y * scaleY) | 0;
      const midx = my * maskWidth + mx;
      const idx = i << 2; // i * 4 using bit shift

      let r = 0, g = 0, b = 0, a = 0;

      if (llMask && llMask[midx] === 1) {
        r = 255; // Red for lane lines
        a = 255;
      }
      if (daMask && daMask[midx] === 1) {
        g = 255; // Green for drivable area
        a = 255;
      }

      overlayPixels[idx] = r;
      overlayPixels[idx + 1] = g;
      overlayPixels[idx + 2] = b;
      overlayPixels[idx + 3] = a;
    }

    this.overlayCtx.putImageData(overlayData, 0, 0);

    // Step 3: Composite overlay with alpha blending (GPU-accelerated)
    this.ctx.globalCompositeOperation = "source-over";
    this.ctx.globalAlpha = 0.5;
    this.ctx.drawImage(this.overlayCanvas, 0, 0);
    this.ctx.globalAlpha = 1.0; // Reset
  }
}

/**
 * AppController
 * - Wires up UI, video sources, model, and rendering loop
 */
class AppController {
  constructor(modelService, renderer, status) {
    this.modelService = modelService;
    this.renderer = renderer;
    this.status = status;

    this.videoEl = document.getElementById("videoElement");
    this.offscreenCanvas = document.createElement("canvas");
    this.offscreenCtx = this.offscreenCanvas.getContext("2d", {
      willReadFrequently: true,
    });

    this.uploadBtn = document.getElementById("uploadVideoBtn");
    this.startCameraBtn = document.getElementById("startCameraBtn");
    this.stopBtn = document.getElementById("stopBtn");
    this.fileInput = document.getElementById("videoFileInput");

    this.currentSource = null;
    this.running = false;
    this.lastFrameTime = 0;
    this.loopFrameId = null;

    this.bindEvents();
  }

  bindEvents() {
    this.uploadBtn.addEventListener("click", () => {
      this.fileInput.click();
    });

    this.fileInput.addEventListener("change", () => {
      const file = this.fileInput.files && this.fileInput.files[0];
      if (!file) return;
      this.startWithFile(file).catch((err) => {
        console.error(err);
        this.status.showError("Could not start video from file.");
      }).finally(() => {
        // Reset file input to allow selecting the same file again
        this.fileInput.value = "";
      });
    });

    this.startCameraBtn.addEventListener("click", () => {
      this.startWithCamera().catch((err) => {
        console.error(err);
        this.status.showError("Could not access camera.");
      });
    });

    this.stopBtn.addEventListener("click", () => {
      this.stop();
    });

    this.videoEl.addEventListener("ended", () => {
      if (this.currentSource instanceof FileVideoSource) {
        this.stop();
      }
    });
  }

  async startWithFile(file) {
    await this.ensureModelReady();
    this.stop();
    
    // Wait a bit to ensure cleanup is complete
    await new Promise(resolve => setTimeout(resolve, 100));
    
    // Ensure video element is completely clean
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl.removeAttribute("src");
      this.videoEl.load(); // Reset the video element
    }
    
    this.currentSource = new FileVideoSource(this.videoEl, file);
    await this.currentSource.start();
    this.status.setSourceStatus(`File: ${file.name}`);
    this.status.showError("");
    this.updateButtons(true);
    this.startLoop();
  }

  async startWithCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.status.showError("Camera not supported in this browser.");
      return;
    }
    await this.ensureModelReady();
    this.stop();
    
    // Wait a bit to ensure cleanup is complete
    await new Promise(resolve => setTimeout(resolve, 100));
    
    // Ensure video element is completely clean
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl.removeAttribute("src");
      this.videoEl.load(); // Reset the video element
    }
    
    this.currentSource = new CameraVideoSource(this.videoEl);
    await this.currentSource.start();
    this.status.setSourceStatus("Camera");
    this.status.showError("");
    this.updateButtons(true);
    this.startLoop();
  }

  stop() {
    // Set running to false first to stop the loop immediately
    this.running = false;
    
    // Cancel any pending animation frame
    if (this.loopFrameId !== null) {
      cancelAnimationFrame(this.loopFrameId);
      this.loopFrameId = null;
    }
    
    // Then clean up the source
    if (this.currentSource) {
      this.currentSource.stop();
      this.currentSource = null;
    }
    
    // Clear the video element to ensure clean state
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl.removeAttribute("src");
      this.videoEl.load(); // Reset the video element
    }
    
    this.status.setSourceStatus("Idle");
    this.updateButtons(false);
  }

  updateButtons(isRunning) {
    this.stopBtn.disabled = !isRunning;
    this.startCameraBtn.disabled = isRunning;
    this.uploadBtn.disabled = isRunning;
  }

  async ensureModelReady() {
    if (!this.modelService.isReady) {
      await this.modelService.init();
    }
  }

  startLoop() {
    if (this.running) return;
    this.running = true;
    this.lastFrameTime = performance.now();
    const loop = async () => {
      // Clear the frame ID since we're processing now
      this.loopFrameId = null;
      
      // Check if we should continue before doing any work
      if (!this.running || !this.currentSource) {
        return;
      }

      const start = performance.now();
      
      // Measure frame capture time
      const captureStart = performance.now();
      const frame = this.currentSource.getFrame(this.offscreenCtx, this.offscreenCanvas);
      const captureEnd = performance.now();
      
      if (frame) {
        try {
          // Measure preprocessing + model prediction time
          const predictStart = performance.now();
          const { daMask, llMask, width, height } = await this.modelService.predict(frame);
          const predictEnd = performance.now();
          
          // Check again after async operation - source might have been stopped
          if (!this.running || !this.currentSource) {
            return;
          }
          
          // Measure rendering time
          const renderStart = performance.now();
          this.renderer.render(frame, daMask, llMask, width, height);
          const renderEnd = performance.now();
          
          const totalEnd = performance.now();
          const captureTime = captureEnd - captureStart;
          const predictTime = predictEnd - predictStart;
          const renderTime = renderEnd - renderStart;
          const totalTime = totalEnd - start;
          const fps = 1000 / totalTime;
          this.status.setPerfStatus(
            `Capture: ${captureTime.toFixed(1)}ms · Model: ${predictTime.toFixed(1)}ms · Render: ${renderTime.toFixed(1)}ms · Total: ${totalTime.toFixed(1)}ms (${fps.toFixed(1)} FPS)`
          );
        } catch (err) {
          console.error("Inference error:", err);
          this.status.showError("Inference failed, see console.");
          this.stop();
          return;
        }
      }

      // Only schedule next frame if we're still running
      if (this.running && this.currentSource) {
        this.loopFrameId = requestAnimationFrame(loop);
      }
    };
    this.loopFrameId = requestAnimationFrame(loop);
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  const status = new DomStatus();
  const displayCanvas = document.getElementById("displayCanvas");
  const renderer = new SegmentationRenderer(displayCanvas);
  const modelService = new ModelService(status);

  // Start loading model in background
  modelService
    .init()
    .catch(() => {
      // errors already reported through status
    });

  new AppController(modelService, renderer, status);
});


