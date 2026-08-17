const promptInput = document.querySelector("#prompt");
const promptCount = document.querySelector("#prompt-count");
const frameSection = document.querySelector("#frame-section");
const form = document.querySelector("#generation-form");
const formMessage = document.querySelector("#form-message");

function updatePromptCount() {
  promptCount.textContent = `${promptInput.value.length} / 2000`;
}

function updateTaskVisibility() {
  const task = document.querySelector('input[name="task"]:checked').value;
  frameSection.hidden = task === "t2va";
  formMessage.textContent = "";
  formMessage.classList.remove("is-error");
}

function setupUpload(kind) {
  const card = document.querySelector(`[data-upload-card="${kind}"]`);
  const input = card.querySelector("input[type=file]");
  const preview = card.querySelector(".upload-preview");
  const removeButton = card.querySelector(".remove-upload");

  input.addEventListener("change", () => {
    const file = input.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.addEventListener("load", () => {
      preview.src = reader.result;
      card.classList.add("has-image");
    });
    reader.readAsDataURL(file);
  });

  removeButton.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    input.value = "";
    preview.removeAttribute("src");
    card.classList.remove("has-image");
  });
}

promptInput.addEventListener("input", updatePromptCount);
document.querySelectorAll('input[name="task"]').forEach((input) => {
  input.addEventListener("change", updateTaskVisibility);
});

setupUpload("first");
setupUpload("last");

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const task = document.querySelector('input[name="task"]:checked').value;
  const firstFrame = document.querySelector("#first-frame").files?.[0];
  const lastFrame = document.querySelector("#last-frame").files?.[0];

  formMessage.classList.remove("is-error");

  if (task === "fl2va" && !firstFrame && !lastFrame) {
    formMessage.textContent = "首尾帧模式至少需要上传一张关键帧。";
    formMessage.classList.add("is-error");
    return;
  }

  formMessage.textContent = "界面参数已就绪，等待后端 API 接入。";
});

updatePromptCount();
updateTaskVisibility();
