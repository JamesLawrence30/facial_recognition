const video = document.getElementById("video");
const videoFallback = document.getElementById("videoFallback");
const cameraToggle = document.getElementById("cameraToggle");
const cameraStatus = document.getElementById("cameraStatus");
const personName = document.getElementById("personName");
const enrollButton = document.getElementById("enrollButton");
const enrollStatus = document.getElementById("enrollStatus");
const recognizeOnce = document.getElementById("recognizeOnce");
const recognizeLoop = document.getElementById("recognizeLoop");
const recognizeStatus = document.getElementById("recognizeStatus");
const resultsList = document.getElementById("resultsList");
const peopleList = document.getElementById("peopleList");
const doctorStatus = document.getElementById("doctorStatus");
const overlay = document.getElementById("overlay");

const canvas = document.createElement("canvas");

let mediaStream = null;
let loopTimer = null;
let inFlight = false;
let detectTimer = null;
let detectInFlight = false;
let currentTrackedFaces = [];
let nextTrackedFaceId = 1;
const MAX_MISSING_FRAMES = 4;

async function refreshDoctor() {
  const response = await fetch("/api/doctor");
  const data = await response.json();
  if (data.lmstudio.reachable) {
    doctorStatus.textContent = `LM Studio reachable at ${data.lmstudio.baseUrl}. Models: ${data.lmstudio.models.join(", ")}`;
  } else {
    doctorStatus.textContent = `LM Studio unavailable: ${data.lmstudio.error}`;
  }
}

async function refreshPeople() {
  const response = await fetch("/api/people");
  const data = await response.json();
  peopleList.innerHTML = "";
  if (data.people.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No enrolled friends yet.";
    peopleList.append(empty);
    return;
  }

  data.people.forEach((name) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = name;
    peopleList.append(chip);
  });
}

async function startCamera() {
  if (mediaStream) {
    stopCamera();
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = mediaStream;
    videoFallback.classList.add("hidden");
    cameraToggle.textContent = "Stop Camera";
    cameraStatus.textContent = "Camera ready.";
    startDetectionLoop();
  } catch (error) {
    cameraStatus.textContent = `Camera error: ${error.message}`;
  }
}

function stopCamera() {
  if (!mediaStream) {
    return;
  }
  mediaStream.getTracks().forEach((track) => track.stop());
  mediaStream = null;
  video.srcObject = null;
  stopRecognitionLoop();
  stopDetectionLoop();
  videoFallback.classList.remove("hidden");
  cameraToggle.textContent = "Start Camera";
  cameraStatus.textContent = "Camera stopped.";
  clearRecognitionView();
}

function captureDataUrl({ maxWidth = null, quality = 0.92 } = {}) {
  if (!mediaStream || !video.videoWidth || !video.videoHeight) {
    throw new Error("Start the camera first.");
  }

  let width = video.videoWidth;
  let height = video.videoHeight;
  if (maxWidth && width > maxWidth) {
    const ratio = maxWidth / width;
    width = Math.round(width * ratio);
    height = Math.round(height * ratio);
  }

  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", quality);
}

async function postJson(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Request failed.");
  }
  return data;
}

async function enrollCurrentFrame() {
  const name = personName.value.trim();
  if (!name) {
    enrollStatus.textContent = "Enter a friend name first.";
    return;
  }

  try {
    enrollButton.disabled = true;
    enrollStatus.textContent = "Saving reference face...";
    const imageDataUrl = captureDataUrl();
    const data = await postJson("/api/enroll", { name, imageDataUrl });
    enrollStatus.textContent = `Saved photo ${data.savedCount} for ${data.person}.`;
    await refreshPeople();
  } catch (error) {
    enrollStatus.textContent = error.message;
  } finally {
    enrollButton.disabled = false;
  }
}

function clearRecognitionView() {
  overlay.innerHTML = "";
  resultsList.innerHTML = "";
  currentTrackedFaces = [];
}

function renderTrackedFaces(faces) {
  overlay.innerHTML = "";

  faces.forEach((face) => {
    const box = document.createElement("div");
    box.className = `face-box${face.match ? "" : " face-box-unidentified"}`;
    box.style.left = `${face.bbox.left * 100}%`;
    box.style.top = `${face.bbox.top * 100}%`;
    box.style.width = `${(face.bbox.right - face.bbox.left) * 100}%`;
    box.style.height = `${(face.bbox.bottom - face.bbox.top) * 100}%`;

    if (face.match) {
      const label = document.createElement("div");
      label.className = "face-box-label";
      label.textContent = `${face.match} (${face.confidence}%)`;
      box.appendChild(label);
    }

    overlay.appendChild(box);
  });
}

function renderResultsList(faces, model = null) {
  resultsList.innerHTML = "";
  const identified = faces.filter((face) => face.match);
  identified.forEach((face, index) => {
    const card = document.createElement("div");
    card.className = "result-card";
    card.innerHTML = `
      <p class="result-label">Face ${index + 1}</p>
      <p class="result-name">${face.match}</p>
      <p class="result-meta">${face.confidence}% confidence${model ? ` via ${model}` : ""}. ${face.reason || ""}</p>
    `;
    resultsList.appendChild(card);
  });
}

function faceCenter(face) {
  return {
    x: (face.bbox.left + face.bbox.right) / 2,
    y: (face.bbox.top + face.bbox.bottom) / 2,
  };
}

function faceDiagonal(face) {
  const width = face.bbox.right - face.bbox.left;
  const height = face.bbox.bottom - face.bbox.top;
  return Math.sqrt(width ** 2 + height ** 2);
}

function normalizeFace(face, frameSize) {
  return {
    ...face,
    bbox: {
      left: face.bbox.left / frameSize.width,
      top: face.bbox.top / frameSize.height,
      right: face.bbox.right / frameSize.width,
      bottom: face.bbox.bottom / frameSize.height,
    },
  };
}

function matchDetectionsToTrackedFaces(detectedFaces) {
  const previousFaces = currentTrackedFaces.map((face) => ({ ...face }));
  const nextFaces = [];
  const usedPrevious = new Set();

  detectedFaces.forEach((detectedFace) => {
    const detectedCenter = faceCenter(detectedFace);
    let bestIndex = -1;
    let bestDistance = Number.POSITIVE_INFINITY;

    previousFaces.forEach((previousFace, index) => {
      if (usedPrevious.has(index)) {
        return;
      }
      const previousCenter = faceCenter(previousFace);
      const distance = Math.hypot(detectedCenter.x - previousCenter.x, detectedCenter.y - previousCenter.y);
      const threshold = Math.max(faceDiagonal(detectedFace), faceDiagonal(previousFace)) * 0.8;
      if (distance <= threshold && distance < bestDistance) {
        bestDistance = distance;
        bestIndex = index;
      }
    });

    if (bestIndex >= 0) {
      usedPrevious.add(bestIndex);
      const previousFace = previousFaces[bestIndex];
      nextFaces.push({
        ...previousFace,
        bbox: detectedFace.bbox,
        missingFrames: 0,
      });
      return;
    }

    nextFaces.push({
      trackId: nextTrackedFaceId++,
      bbox: detectedFace.bbox,
      match: null,
      confidence: null,
      reason: "",
      lastModel: null,
      missingFrames: 0,
    });
  });

  previousFaces.forEach((previousFace, index) => {
    if (usedPrevious.has(index)) {
      return;
    }
    const missingFrames = (previousFace.missingFrames || 0) + 1;
    if (missingFrames > MAX_MISSING_FRAMES) {
      return;
    }
    nextFaces.push({
      ...previousFace,
      missingFrames,
    });
  });

  currentTrackedFaces = nextFaces;
  return nextFaces;
}

function applyRecognitionResults(data) {
  const recognizedFaces = data.faces.map((face) => {
    const normalizedFace = normalizeFace(face, data.frameSize);
    return {
      bbox: normalizedFace.bbox,
      match: face.match,
      confidence: face.confidence,
      reason: face.reason,
      lastModel: data.model,
    };
  });

  const usedTracked = new Set();
  recognizedFaces.forEach((recognizedFace) => {
    const recognizedCenter = faceCenter(recognizedFace);
    let bestTrackedIndex = -1;
    let bestDistance = Number.POSITIVE_INFINITY;

    currentTrackedFaces.forEach((trackedFace, index) => {
      if (usedTracked.has(index)) {
        return;
      }
      const trackedCenter = faceCenter(trackedFace);
      const distance = Math.hypot(recognizedCenter.x - trackedCenter.x, recognizedCenter.y - trackedCenter.y);
      const threshold = Math.max(faceDiagonal(recognizedFace), faceDiagonal(trackedFace)) * 0.9;
      if (distance <= threshold && distance < bestDistance) {
        bestDistance = distance;
        bestTrackedIndex = index;
      }
    });

    if (bestTrackedIndex >= 0) {
      usedTracked.add(bestTrackedIndex);
      const trackedFace = currentTrackedFaces[bestTrackedIndex];
      trackedFace.match = recognizedFace.match;
      trackedFace.confidence = recognizedFace.confidence;
      trackedFace.reason = recognizedFace.reason;
      trackedFace.lastModel = recognizedFace.lastModel;
      trackedFace.missingFrames = 0;
      return;
    }

    const syntheticFace = {
      trackId: nextTrackedFaceId++,
      bbox: recognizedFace.bbox,
      match: recognizedFace.match,
      confidence: recognizedFace.confidence,
      reason: recognizedFace.reason,
      lastModel: recognizedFace.lastModel,
      missingFrames: 0,
    };
    currentTrackedFaces.push(syntheticFace);
  });

  renderTrackedFaces(currentTrackedFaces);
  renderResultsList(currentTrackedFaces, data.model);
}

async function recognizeCurrentFrame() {
  if (inFlight) {
    return;
  }

  try {
    inFlight = true;
    recognizeStatus.textContent = "Analyzing frame...";
    const imageDataUrl = captureDataUrl({ maxWidth: 960, quality: 0.88 });
    const data = await postJson("/api/recognize", { imageDataUrl });
    applyRecognitionResults(data);
    recognizeStatus.textContent = `Found ${data.faceCount} face${data.faceCount === 1 ? "" : "s"}.`;
  } catch (error) {
    recognizeStatus.textContent = error.message;
  } finally {
    inFlight = false;
  }
}

async function detectCurrentFrame() {
  if (!mediaStream || detectInFlight || !video.videoWidth || !video.videoHeight) {
    return;
  }

  try {
    detectInFlight = true;
    const imageDataUrl = captureDataUrl({ maxWidth: 640, quality: 0.75 });
    const data = await postJson("/api/detect", { imageDataUrl });
    const normalizedFaces = data.faces.map((face) => normalizeFace(face, data.frameSize));
    matchDetectionsToTrackedFaces(normalizedFaces);
    renderTrackedFaces(currentTrackedFaces);
    renderResultsList(currentTrackedFaces);
  } catch (_error) {
    // Ignore transient detection failures to keep the UI responsive.
  } finally {
    detectInFlight = false;
  }
}

function startRecognitionLoop() {
  if (loopTimer) {
    stopRecognitionLoop();
    return;
  }

  loopTimer = window.setInterval(() => {
    void recognizeCurrentFrame();
  }, 2000);
  recognizeLoop.textContent = "Stop Live Scan";
  recognizeStatus.textContent = "Live scan started.";
  void recognizeCurrentFrame();
}

function stopRecognitionLoop() {
  if (!loopTimer) {
    return;
  }
  window.clearInterval(loopTimer);
  loopTimer = null;
  recognizeLoop.textContent = "Start Live Scan";
}

function startDetectionLoop() {
  if (detectTimer) {
    return;
  }
  detectTimer = window.setInterval(() => {
    void detectCurrentFrame();
  }, 350);
  void detectCurrentFrame();
}

function stopDetectionLoop() {
  if (!detectTimer) {
    return;
  }
  window.clearInterval(detectTimer);
  detectTimer = null;
}

cameraToggle.addEventListener("click", () => {
  void startCamera();
});

enrollButton.addEventListener("click", () => {
  void enrollCurrentFrame();
});

recognizeOnce.addEventListener("click", () => {
  void recognizeCurrentFrame();
});

recognizeLoop.addEventListener("click", () => {
  startRecognitionLoop();
});

window.addEventListener("beforeunload", () => {
  stopCamera();
});

void refreshDoctor();
void refreshPeople();
