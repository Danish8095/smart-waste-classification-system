const DISPOSAL_ADVICE = {
  cardboard: {
    recyclable: true,
    status: "♻️ Recyclable",
    text: "Flatten boxes to save space, remove packing tape or plastic liners, and keep dry before placing in the recycling bin."
  },
  glass: {
    recyclable: true,
    status: "♻️ Recyclable",
    text: "Rinse jars and bottles to remove food residue. Remove metal lids (recycle separately). Do not include broken window glass or ceramics."
  },
  metal: {
    recyclable: true,
    status: "♻️ Recyclable",
    text: "Empty and rinse cans or foil. Crushing aluminum cans is optional; check local rules for aerosol cans."
  },
  paper: {
    recyclable: true,
    status: "♻️ Recyclable",
    text: "Keep paper clean and dry. Remove plastic windows or metal bindings. Greasy or food-soiled paper (like pizza boxes) belongs in compost or trash."
  },
  plastic: {
    recyclable: true,
    status: "♻️ Check Local Recycling",
    text: "Empty, rinse, and replace caps if accepted locally. Check the resin code (#1 PET and #2 HDPE are most widely recycled)."
  },
  trash: {
    recyclable: false,
    status: "🗑️ Non-Recyclable / General Waste",
    text: "Place in the general waste bin. Keep out of recycling streams to avoid contaminating recyclable materials."
  }
};

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const cameraInput = document.getElementById("camera-input");
const previewContainer = document.getElementById("preview-container");
const previewImg = document.getElementById("preview-img");
const clearBtn = document.getElementById("clear-btn");
const loadingEl = document.getElementById("loading");
const errorBox = document.getElementById("error-box");
const resultCard = document.getElementById("result-card");
const lowConfBanner = document.getElementById("low-confidence-banner");
const predictedClassEl = document.getElementById("predicted-class");
const confidenceTextEl = document.getElementById("confidence-text");
const confidenceBarEl = document.getElementById("confidence-bar");
const adviceStatusEl = document.getElementById("advice-status");
const adviceTextEl = document.getElementById("advice-text");
const probabilitiesListEl = document.getElementById("probabilities-list");

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function resetUI() {
  hideError();
  previewContainer.classList.add("hidden");
  previewImg.src = "";
  resultCard.classList.add("hidden");
  fileInput.value = "";
  cameraInput.value = "";
}

async function handleFile(file) {
  if (!file) return;
  hideError();
  resultCard.classList.add("hidden");

  if (!file.type.startsWith("image/")) {
    showError("Please select a valid image file (JPEG, PNG, WebP, or BMP).");
    return;
  }

  if (file.size > 10 * 1024 * 1024) {
    showError("File is too large. Maximum allowed size is 10 MB.");
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewContainer.classList.remove("hidden");
  };
  reader.readAsDataURL(file);

  const formData = new FormData();
  formData.append("file", file);

  loadingEl.classList.remove("hidden");
  try {
    const resp = await fetch("/predict", { method: "POST", body: formData });
    const data = await resp.json();

    if (!resp.ok) {
      showError(data.detail || "Prediction failed.");
      return;
    }

    renderResult(data);
  } catch (err) {
    showError("Network error while contacting the server.");
  } finally {
    loadingEl.classList.add("hidden");
  }
}

function renderResult(data) {
  const pct = (data.confidence * 100).toFixed(1);
  predictedClassEl.textContent = data.predicted_class;
  confidenceTextEl.textContent = `${pct}%`;
  confidenceBarEl.style.width = `${pct}%`;

  if (data.low_confidence || data.confidence < 0.6) {
    lowConfBanner.classList.remove("hidden");
  } else {
    lowConfBanner.classList.add("hidden");
  }

  const advice = DISPOSAL_ADVICE[data.predicted_class] || DISPOSAL_ADVICE.trash;
  adviceStatusEl.textContent = advice.status;
  adviceTextEl.textContent = advice.text;

  const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  probabilitiesListEl.innerHTML = sorted
    .map(([cls, prob]) => {
      const p = (prob * 100).toFixed(1);
      return `
        <div class="prob-row">
          <span class="prob-name">${cls}</span>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width: ${p}%"></div>
          </div>
          <span class="prob-pct">${p}%</span>
        </div>
      `;
    })
    .join("");

  resultCard.classList.remove("hidden");
}

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
cameraInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
clearBtn.addEventListener("click", resetUI);

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});
