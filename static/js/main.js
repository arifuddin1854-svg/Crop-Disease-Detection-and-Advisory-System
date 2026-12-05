/**
 * Frontend interactions for Crop Disease Detection and Advisory System:
 * - Drag & drop + file picker image validation and instant preview
 * - One-click sample image selection
 * - Form submission loading state
 * - Disease reference library search filter
 */

document.addEventListener("DOMContentLoaded", () => {
  const dropzone = document.getElementById("uploadDropzone");
  const fileInput = document.getElementById("leafImageInput");
  const cameraBtn = document.getElementById("cameraCaptureBtn");
  const cameraInput = document.getElementById("cameraCaptureInput");
  const sampleInput = document.getElementById("sampleFilenameInput");
  const previewWrapper = document.getElementById("previewWrapper");
  const previewImg = document.getElementById("imagePreview");
  const previewName = document.getElementById("previewFileName");
  const previewMeta = document.getElementById("previewMeta");
  const clearPreviewBtn = document.getElementById("clearPreviewBtn");
  const predictBtn = document.getElementById("predictSubmitBtn");
  const uploadForm = document.getElementById("detectForm");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const clientAlert = document.getElementById("clientValidationAlert");
  const sampleCards = document.querySelectorAll(".sample-card");

  const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"];
  const MAX_BYTES = 8 * 1024 * 1024; // 8 MB

  function showClientError(message) {
    if (!clientAlert) return;
    clientAlert.textContent = message;
    clientAlert.classList.remove("d-none");
  }

  function clearClientError() {
    if (!clientAlert) return;
    clientAlert.classList.add("d-none");
    clientAlert.textContent = "";
  }

  function resetSampleSelection() {
    if (sampleInput) sampleInput.value = "";
    sampleCards.forEach((card) => card.classList.remove("active"));
  }

  function enablePreview(src, nameText, metaText) {
    if (!previewWrapper || !previewImg) return;
    previewImg.src = src;
    if (previewName) previewName.textContent = nameText;
    if (previewMeta) previewMeta.textContent = metaText;
    previewWrapper.classList.remove("d-none");
    if (predictBtn) predictBtn.disabled = false;
  }

  function clearPreview() {
    if (fileInput) fileInput.value = "";
    resetSampleSelection();
    clearClientError();
    if (previewWrapper) previewWrapper.classList.add("d-none");
    if (previewImg) previewImg.src = "";
    if (predictBtn) predictBtn.disabled = true;
  }

  function handleSelectedFile(file) {
    clearClientError();
    if (!file) return;

    const parts = file.name.split(".");
    const ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      clearPreview();
      showClientError(
        "Unsupported file type. Please choose a JPG, JPEG, or PNG leaf image."
      );
      return;
    }

    if (file.size > MAX_BYTES) {
      clearPreview();
      showClientError(
        "File size exceeds 8 MB. Please select a smaller leaf image."
      );
      return;
    }

    resetSampleSelection();

    const reader = new FileReader();
    reader.onload = (event) => {
      const sizeKB = (file.size / 1024).toFixed(1);
      enablePreview(
        event.target.result,
        file.name,
        `Uploaded file • ${sizeKB} KB • Ready for CNN analysis`
      );
    };
    reader.readAsDataURL(file);
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        const dt = new DataTransfer();
        dt.items.add(files[0]);
        fileInput.files = dt.files;
        handleSelectedFile(files[0]);
      }
    });

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        handleSelectedFile(e.target.files[0]);
      }
    });
  }

  if (cameraBtn && cameraInput && fileInput) {
    cameraBtn.addEventListener("click", () => cameraInput.click());
    cameraInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        const dt = new DataTransfer();
        dt.items.add(e.target.files[0]);
        fileInput.files = dt.files;
        handleSelectedFile(e.target.files[0]);
      }
    });
  }

  // Optional GPS coordinates for weather spray alert
  const useGpsBtn = document.getElementById("useGpsBtn");
  const gpsStatusText = document.getElementById("gpsStatusText");
  const latInput = document.getElementById("weatherLatInput");
  const lonInput = document.getElementById("weatherLonInput");
  const cityInput = document.getElementById("weatherCityInput");

  if (useGpsBtn && navigator.geolocation) {
    useGpsBtn.addEventListener("click", () => {
      if (gpsStatusText) gpsStatusText.textContent = "Locating GPS coordinates...";
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          if (latInput) latInput.value = pos.coords.latitude.toFixed(4);
          if (lonInput) lonInput.value = pos.coords.longitude.toFixed(4);
          if (cityInput && !cityInput.value.trim()) {
            cityInput.value = "GPS Field Location";
          }
          if (gpsStatusText) {
            gpsStatusText.textContent = `GPS locked (${pos.coords.latitude.toFixed(3)}, ${pos.coords.longitude.toFixed(3)})`;
          }
        },
        () => {
          if (gpsStatusText) {
            gpsStatusText.textContent = "GPS unavailable — you can enter your city name manually.";
          }
        },
        { timeout: 6000 }
      );
    });
  }

  if (clearPreviewBtn) {
    clearPreviewBtn.addEventListener("click", clearPreview);
  }

  // Clickable sample images
  sampleCards.forEach((card) => {
    card.addEventListener("click", () => {
      clearClientError();
      if (fileInput) fileInput.value = "";
      sampleCards.forEach((c) => c.classList.remove("active"));
      card.classList.add("active");

      const filename = card.dataset.sampleFilename;
      const sampleUrl = card.dataset.sampleUrl;
      const sampleLabel = card.dataset.sampleLabel;

      if (sampleInput) sampleInput.value = filename || "";
      enablePreview(
        sampleUrl,
        sampleLabel || filename,
        "Sample test image • Held out from training set • Ready for CNN analysis"
      );
    });
  });

  if (uploadForm) {
    uploadForm.addEventListener("submit", (e) => {
      const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;
      const hasSample = sampleInput && sampleInput.value.trim().length > 0;
      if (!hasFile && !hasSample) {
        e.preventDefault();
        showClientError("Please upload a leaf image or pick a sample image first.");
        return;
      }
      if (loadingOverlay) {
        loadingOverlay.classList.add("show");
      }
    });
  }

  // Disease library search filter (/diseases)
  const diseaseSearch = document.getElementById("diseaseSearchInput");
  if (diseaseSearch) {
    const items = document.querySelectorAll(".disease-library-item");
    const emptyState = document.getElementById("diseaseSearchEmpty");
    diseaseSearch.addEventListener("input", () => {
      const query = diseaseSearch.value.trim().toLowerCase();
      let visibleCount = 0;
      items.forEach((item) => {
        const text = (item.dataset.searchText || "").toLowerCase();
        const match = text.includes(query);
        item.classList.toggle("d-none", !match);
        if (match) visibleCount += 1;
      });
      if (emptyState) {
        emptyState.classList.toggle("d-none", visibleCount > 0);
      }
    });
  }
});
