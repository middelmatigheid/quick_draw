const KitchenModels = (() => {
  // Один порядок классов для обеих моделей из ноутбука.
  const classes = ["Ложка", "Вилка", "Нож", "Сковорода", "Чайник", "Кружка", "Тостер", "Микроволновка", "Духовка", "Посудомойка"];

  function load(kind, data) {
    if (data.format !== `kitchen-${kind}-v1` || !Array.isArray(data.classes) ||
        data.classes.length !== classes.length || data.classes.some((name, i) => name !== classes[i])) {
      throw new Error("Не совпадают классы модели");
    }
    function tensor(name, shape) {
      const entry = data.tensors?.[name];
      const size = shape.reduce((product, dimension) => product * dimension, 1);
      if (!entry || !Array.isArray(entry.shape) || entry.shape.join() !== shape.join() ||
          !Array.isArray(entry.values) || entry.values.length !== size ||
          !entry.values.every(Number.isFinite)) {
        throw new Error("Некорректный тензор " + name);
      }
      return Float32Array.from(entry.values);
    }
    if (kind === "mlp") {
      return {
        firstWeights: tensor("fc1.weight", [128, 784]),
        firstBias: tensor("fc1.bias", [128]),
        secondWeights: tensor("fc2.weight", [64, 128]),
        secondBias: tensor("fc2.bias", [64]),
        outputWeights: tensor("fc3.weight", [10, 64]),
        outputBias: tensor("fc3.bias", [10]),
      };
    }

    return {
      firstKernel: tensor("conv1.weight", [16, 1, 3, 3]),
      firstBias: tensor("conv1.bias", [16]),
      secondKernel: tensor("conv2.weight", [32, 16, 3, 3]),
      secondBias: tensor("conv2.bias", [32]),
      outputWeights: tensor("classifier.weight", [10, 1568]),
      outputBias: tensor("classifier.bias", [10]),
    };
  }

  // PyTorch хранит карты в порядке канал, строка, столбец.
  function convolveRelu(input, size, inputChannels, outputChannels, kernel, bias) {
    const plane = size * size;
    const output = new Float32Array(outputChannels * plane);
    for (let outChannel = 0; outChannel < outputChannels; outChannel += 1) {
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          let total = bias[outChannel];
          for (let inChannel = 0; inChannel < inputChannels; inChannel += 1) {
            const filterOffset = (outChannel * inputChannels + inChannel) * 9;
            for (let ky = 0; ky < 3; ky += 1) {
              const yy = y + ky - 1;
              if (yy < 0 || yy >= size) continue;
              for (let kx = 0; kx < 3; kx += 1) {
                const xx = x + kx - 1;
                if (xx < 0 || xx >= size) continue;
                total += input[inChannel * plane + yy * size + xx] * kernel[filterOffset + ky * 3 + kx];
              }
            }
          }
          output[outChannel * plane + y * size + x] = Math.max(0, total);
        }
      }
    }
    return output;
  }

  function maxPool(input, size, channels) {
    const half = size / 2;
    const output = new Float32Array(channels * half * half);
    let cursor = 0;
    for (let channel = 0; channel < channels; channel += 1) {
      for (let y = 0; y < size; y += 2) {
        for (let x = 0; x < size; x += 2) {
          const start = channel * size * size + y * size + x;
          output[cursor] = Math.max(input[start], input[start + 1], input[start + size], input[start + size + 1]);
          cursor += 1;
        }
      }
    }
    return output;
  }

  function dense(input, weights, bias) {
    const output = new Float32Array(bias.length);
    for (let neuron = 0; neuron < output.length; neuron += 1) {
      let total = bias[neuron];
      const offset = neuron * input.length;
      for (let i = 0; i < input.length; i += 1) {
        total += input[i] * weights[offset + i];
      }
      output[neuron] = total;
    }
    return output;
  }

  function cnnLogits(input, weights) {
    const first = maxPool(convolveRelu(input, 28, 1, 16, weights.firstKernel, weights.firstBias), 28, 16);
    const features = maxPool(convolveRelu(first, 14, 16, 32, weights.secondKernel, weights.secondBias), 14, 32);
    return dense(features, weights.outputWeights, weights.outputBias);
  }

  function mlpLogits(input, weights) {
    const first = dense(input, weights.firstWeights, weights.firstBias).map(value => Math.max(0, value));
    const second = dense(first, weights.secondWeights, weights.secondBias).map(value => Math.max(0, value));
    return dense(second, weights.outputWeights, weights.outputBias);
  }

  function predict(kind, input, weights) {
    if (input.length !== 28 * 28) throw new Error("Размер входа модели должен быть 28×28");
    const scores = kind === "mlp" ? mlpLogits(input, weights) : cnnLogits(input, weights);

    // Softmax переводит оценки классов в вероятности. Вычитаем максимум для устойчивости.
    const highest = Math.max(...scores);
    const exponents = Array.from(scores, score => Math.exp(score - highest));
    const total = exponents.reduce((sum, exponent) => sum + exponent, 0);
    return exponents.map((exponent, index) => ({ index, probability: exponent / total }))
      .sort((left, right) => right.probability - left.probability);
  }

  return { classes, load, predict };
})();

(() => {
  const drawing = document.getElementById("drawing");
  const predictions = document.getElementById("predictions");
  const modelStatus = document.getElementById("model-status");
  const modelButtons = [...document.querySelectorAll("[data-model]")];
  const weightFiles = { cnn: "../models/cnn_model.json", mlp: "../models/mlp_model.json" };
  const weightRequests = {};
  const undo = document.getElementById("undo");
  const clear = document.getElementById("clear");

  const pen = drawing.getContext("2d");
  const ink = getComputedStyle(drawing).getPropertyValue("--ink").trim();
  const input = document.createElement("canvas");
  input.width = input.height = 28;
  const inputPen = input.getContext("2d", { alpha: false, willReadFrequently: true });
  const raster = document.createElement("canvas");
  raster.width = raster.height = input.width * 4;
  const rasterPen = raster.getContext("2d", { alpha: false });
  const strokes = [];
  const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
  const rows = KitchenModels.classes.map(name => {
    const row = document.createElement("li");
    row.className = "prediction";
    const label = document.createElement("span");
    label.textContent = name;
    const value = document.createElement("span");
    value.className = "prediction-value";
    value.textContent = "—";
    const bar = document.createElement("progress");
    bar.max = 1;
    bar.value = 0;
    bar.setAttribute("aria-hidden", "true");
    row.append(label, value, bar);
    predictions.append(row);
    return { row, value, bar };
  });
  let activeModel = "cnn";
  let weights;
  let activePointer = null;
  let frame = null;

  function drawPaths(context, width, color, project) {
    context.lineWidth = width;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = context.fillStyle = color;

    for (const stroke of strokes) {
      const [x, y] = project(stroke[0]);
      context.beginPath();
      if (stroke.length === 1) {
        context.arc(x, y, width / 2, 0, Math.PI * 2);
        context.fill();
        continue;
      }

      context.moveTo(x, y);
      for (let index = 1; index < stroke.length; index += 1) {
        context.lineTo(...project(stroke[index]));
      }
      context.stroke();
    }
  }

  function makeInput() {
    rasterPen.fillStyle = "#000";
    rasterPen.fillRect(0, 0, raster.width, raster.height);
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    for (const stroke of strokes) {
      for (const [x, y] of stroke) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
    }

    // Размер холста и толщина штриха из подготовки данных в ноутбуке.
    const rasterScale = raster.width / 306;
    const span = Math.max(right - left, bottom - top, 16);
    const scale = 255 * rasterScale / span;
    const center = raster.width / 2;
    const centerX = (left + right) / 2;
    const centerY = (top + bottom) / 2;
    drawPaths(rasterPen, 16 * rasterScale, "#fff", ([x, y]) => [
      center + (x - centerX) * scale, center + (y - centerY) * scale,
    ]);

    inputPen.imageSmoothingQuality = "high";
    inputPen.drawImage(raster, 0, 0, input.width, input.height);
    const rgba = inputPen.getImageData(0, 0, input.width, input.height).data;
    const pixels = new Float32Array(input.width * input.height);
    for (let index = 0; index < pixels.length; index += 1) {
      pixels[index] = rgba[index * 4] / 255;
    }
    return pixels;
  }

  function paintPredictions() {
    if (!weights || !strokes.length) {
      for (const { row, value, bar } of rows) {
        row.classList.remove("is-best");
        value.textContent = "—";
        bar.value = 0;
      }
      return;
    }

    const guesses = KitchenModels.predict(activeModel, makeInput(), weights);
    for (const { index, probability } of guesses) {
      const { row, value, bar } = rows[index];
      row.classList.toggle("is-best", index === guesses[0].index);
      value.textContent = percent.format(probability);
      bar.value = probability;
    }
  }

  async function loadWeights(kind) {
    if (location.protocol !== "file:") {
      try {
        const response = await fetch(weightFiles[kind], { cache: "no-cache" });
        if (response.ok) return KitchenModels.load(kind, await response.json());
      } catch {
        // Используем копию весов, встроенную в HTML.
      }
    }

    const embedded = document.getElementById(kind + "-model").textContent;
    return KitchenModels.load(kind, JSON.parse(embedded));
  }

  async function selectModel(kind) {
    activeModel = kind;
    weights = undefined;
    for (const button of modelButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.model === kind));
    }
    modelStatus.textContent = "Загружаю веса " + kind.toUpperCase() + "…";
    modelStatus.hidden = false;
    schedulePaint();

    if (!weightRequests[kind]) {
      weightRequests[kind] = loadWeights(kind).catch(error => {
        delete weightRequests[kind];
        throw error;
      });
    }

    try {
      const loaded = await weightRequests[kind];
      if (activeModel !== kind) return;
      weights = loaded;
      modelStatus.hidden = true;
      schedulePaint();
    } catch {
      if (activeModel === kind) {
        modelStatus.textContent = "Не удалось загрузить веса " + kind.toUpperCase() + ".";
      }
    }
  }

  function paint() {
    frame = null;
    pen.clearRect(0, 0, drawing.width, drawing.height);
    drawPaths(pen, 9.5, ink, point => point);
    paintPredictions();
    undo.disabled = clear.disabled = strokes.length === 0;
  }

  function schedulePaint() {
    if (frame === null) frame = requestAnimationFrame(paint);
  }

  function point(event) {
    const rect = drawing.getBoundingClientRect();
    const x = (event.clientX - rect.left) * drawing.width / rect.width;
    const y = (event.clientY - rect.top) * drawing.height / rect.height;
    return [
      Math.max(0, Math.min(drawing.width, x)),
      Math.max(0, Math.min(drawing.height, y)),
    ];
  }

  function finishStroke() {
    const pointer = activePointer;
    activePointer = null;
    if (pointer !== null && drawing.hasPointerCapture(pointer)) {
      drawing.releasePointerCapture(pointer);
    }
  }

  drawing.addEventListener("pointerdown", event => {
    if (activePointer !== null || event.button !== 0) return;
    activePointer = event.pointerId;
    drawing.setPointerCapture(activePointer);
    strokes.push([point(event)]);
    schedulePaint();
  });

  drawing.addEventListener("pointermove", event => {
    if (event.pointerId !== activePointer) return;
    const samples = event.getCoalescedEvents?.();
    const stroke = strokes.at(-1);
    for (const sample of samples?.length ? samples : [event]) {
      stroke.push(point(sample));
    }
    schedulePaint();
  });

  drawing.addEventListener("pointerup", event => {
    if (event.pointerId !== activePointer) return;
    const stroke = strokes.at(-1);
    const [x, y] = point(event);
    const [lastX, lastY] = stroke.at(-1);
    if (x !== lastX || y !== lastY) stroke.push([x, y]);
    finishStroke();
    schedulePaint();
  });

  for (const type of ["pointercancel", "lostpointercapture"]) {
    drawing.addEventListener(type, event => {
      if (event.pointerId === activePointer) finishStroke();
    });
  }

  undo.addEventListener("click", () => {
    finishStroke();
    strokes.pop();
    schedulePaint();
  });

  clear.addEventListener("click", () => {
    finishStroke();
    strokes.length = 0;
    schedulePaint();
  });

  for (const button of modelButtons) {
    button.addEventListener("click", () => selectModel(button.dataset.model));
  }

  selectModel(activeModel);
})();
