const form = document.querySelector("#studio");
const script = document.querySelector("#script");
const language = document.querySelector("#language");
const counter = document.querySelector("#count");
const reference = document.querySelector("#reference");
const button = document.querySelector("#generate");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const player = document.querySelector("#player");
const download = document.querySelector("#download");
let audioUrl;

function updateCount() {
  counter.textContent = `${script.value.length} / ${script.maxLength}`;
}

function updateLanguage() {
  const languageHelp = document.querySelector("#language-help");
  const examples = {
    hi: ["नमस्ते! आज हम एक नई कहानी सुनेंगे।", "For Hindi, type in देवनागरी."],
    hinglish: ["Namaste! Kal ki meeting ka time confirm kar do.", "Type Hindi in English letters, or mix देवनागरी and English."],
    en: ["Hello! Today we're going to tell a new story.", ""],
  };
  const [example, help] = examples[language.value];
  script.placeholder = example;
  languageHelp.textContent = help;
  languageHelp.hidden = !help;
}

function showStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
  status.hidden = !message;
}

async function generateAudio(audioFile) {
  const data = new FormData(form);
  if (form.hasAttribute("data-hosted")) {
    const { generateHostedAudio } = await import("./hosted-voice.js");
    return generateHostedAudio(data, audioFile, showStatus);
  }
  const response = await fetch("/api/generate", { method: "POST", body: data });
  if (!response.ok) {
    const details = await response.json().catch(() => ({}));
    throw new Error(details.error || "Could not generate audio. Please try again.");
  }
  return response.blob();
}

script.addEventListener("input", updateCount);
language.addEventListener("change", updateLanguage);
const formats = {
  speed: value => `${value.toFixed(2)}×`,
  pitch: value => `${value > 0 ? "+" : ""}${value} st`,
  expression: value => `${Math.round(value * 100)}%`,
};
for (const control of form.querySelectorAll('input[type="range"]')) {
  const updateValue = () => {
    const value = formats[control.name](control.valueAsNumber);
    document.querySelector(`#${control.id}-value`).value = value;
    control.setAttribute("aria-valuetext", value);
  };
  control.addEventListener("input", updateValue);
  updateValue();
}
updateCount();
updateLanguage();
if (form.hasAttribute("data-hosted")) {
  import("./hosted-voice.js")
    .then(({ setupHuggingFaceAccount }) => setupHuggingFaceAccount())
    .catch(() => {
      document.querySelector("#hf-account-status").textContent = "Hugging Face sign-in could not load.";
    });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  const audioFile = reference.files[0];
  if (!audioFile) return;
  if (audioFile.size > 15 * 1024 * 1024) {
    showStatus("Please choose a reference clip under 15 MB.", true);
    return;
  }

  button.disabled = true;
  button.textContent = "Generating…";
  showStatus("Working on your audio…");
  try {
    const audio = await generateAudio(audioFile);
    const previousUrl = audioUrl;
    audioUrl = URL.createObjectURL(audio);
    player.src = audioUrl;
    download.href = audioUrl;
    if (previousUrl) URL.revokeObjectURL(previousUrl);
    result.hidden = false;
    showStatus("Your audio is ready.");
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "Generate voice";
  }
});
