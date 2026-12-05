// Small UI behaviours that htmx does not cover.

const scroller = document.getElementById("scroller");
const composer = document.getElementById("composer");
const input = composer.querySelector("textarea");
const sendButton = composer.querySelector(".send");
const stopButton = composer.querySelector(".stop");
const isTouch = window.matchMedia("(pointer: coarse)").matches;

// --- keep the thread scrolled to the bottom unless the user scrolled up ---

let stickToBottom = true;

function scrollToBottom() {
  scroller.scrollTop = scroller.scrollHeight;
}

scroller.addEventListener("scroll", () => {
  const distance = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
  stickToBottom = distance < 80;
});

document.body.addEventListener("htmx:sseMessage", () => {
  if (stickToBottom) scrollToBottom();
});

document.body.addEventListener("htmx:afterSwap", (event) => {
  if (event.detail.target === document.getElementById("thread") && stickToBottom) {
    scrollToBottom();
  }
});

// The thread's viewport shrinks when the composer grows (longer text, image
// previews) or the top bar opens a panel; stay at the bottom if we were there.
new ResizeObserver(() => {
  if (stickToBottom) scrollToBottom();
}).observe(scroller);

scrollToBottom();

// --- composer: auto-grow, and Enter to send on devices with a keyboard ---

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight + 2}px`;
}

input.addEventListener("input", resizeInput);

input.addEventListener("keydown", (event) => {
  // isComposing: Enter confirms IME input (e.g. Japanese) and must not send.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !isTouch) {
    event.preventDefault();
    if (!isBusy()) composer.requestSubmit();
  }
});

// Set when Send had keyboard focus as a message went out; syncBusyState then moves
// focus to Stop. It can't tell by itself: hx-disabled-elt disables Send during the
// request, and the browser drops focus from a disabled button.
let sendHadFocus = false;

composer.addEventListener("htmx:beforeRequest", (event) => {
  stickToBottom = true;
  // Stop's own request bubbles up here too.
  if (event.detail.elt === composer) sendHadFocus = document.activeElement === sendButton;
});

// A failed send starts no reply, so there is no Stop to move focus to.
composer.addEventListener("htmx:afterRequest", (event) => {
  if (event.detail.elt === composer && !event.detail.successful) sendHadFocus = false;
});

composer.addEventListener("reset", () => {
  // The value is cleared after this event, so resize on the next frame.
  requestAnimationFrame(resizeInput);
});

// --- composer: attach images from the picker or by pasting (vision models only) ---

// The selected files live in `attachments`. After every change they are written
// back to the file input with a DataTransfer, so the normal htmx submit sends them.
// The limits match the server's, which checks them again.

const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"];
const MAX_IMAGES = 10;
const MAX_IMAGE_BYTES = 20 * 1024 * 1024;

const fileInput = document.getElementById("attach-input");
const previews = document.getElementById("attachments");
let attachments = [];

// The attach button is replaced out of band when the model changes, so look it up each time.
function canAttach() {
  const button = document.getElementById("attach-button");
  return button !== null && !button.hidden;
}

function addAttachments(files) {
  const problems = [];
  for (const file of files) {
    if (!IMAGE_TYPES.includes(file.type)) {
      problems.push(`${file.name}: only PNG, JPEG, WebP and GIF images can be sent.`);
    } else if (file.size > MAX_IMAGE_BYTES) {
      problems.push(`${file.name}: images must be 20 MB or smaller.`);
    } else if (attachments.length >= MAX_IMAGES) {
      problems.push(`${file.name}: at most ${MAX_IMAGES} images can be sent at once.`);
    } else {
      attachments.push(file);
    }
  }
  if (problems.length > 0) alert(problems.join("\n"));
  renderAttachments();
}

function renderAttachments() {
  const transfer = new DataTransfer();
  attachments.forEach((file) => transfer.items.add(file));
  fileInput.files = transfer.files;
  // Images alone make a valid message.
  input.required = attachments.length === 0;

  previews.querySelectorAll("img").forEach((image) => URL.revokeObjectURL(image.src));
  previews.replaceChildren(...attachments.map(attachmentPreview));
}

function attachmentPreview(file, index) {
  const image = document.createElement("img");
  image.src = URL.createObjectURL(file);
  image.alt = file.name;

  const remove = document.createElement("button");
  remove.className = "remove-image";
  remove.type = "button";
  remove.setAttribute("aria-label", `Remove ${file.name}`);
  remove.textContent = "×";
  remove.addEventListener("click", () => {
    attachments.splice(index, 1);
    renderAttachments();
  });

  const item = document.createElement("div");
  item.className = "attachment";
  item.append(image, remove);
  return item;
}

document.body.addEventListener("click", (event) => {
  if (event.target.closest("#attach-button")) fileInput.click();
});

fileInput.addEventListener("change", () => addAttachments([...fileInput.files]));

input.addEventListener("paste", (event) => {
  const images = [...event.clipboardData.files].filter((file) => file.type.startsWith("image/"));
  if (images.length === 0 || !canAttach()) return;
  event.preventDefault();
  addAttachments(images);
});

// Cleared after a successful send (the form is reset on htmx:afterRequest).
composer.addEventListener("reset", () => {
  attachments = [];
  renderAttachments();
});

// Switching to a model without vision hides the button and drops the selection.
document.body.addEventListener("htmx:afterSettle", () => {
  if (attachments.length > 0 && !canAttach()) {
    attachments = [];
    renderAttachments();
  }
});

// --- edit form: × drops an image; the text may be empty while images remain ---

document.body.addEventListener("click", (event) => {
  const remove = event.target.closest(".edit-form .remove-image");
  if (!remove) return;
  const form = remove.closest(".edit-form");
  remove.closest(".attachment").remove();
  form.querySelector("textarea").required = form.querySelector(".attachment") === null;
});

// --- code blocks in replies: Copy copies the code ---

// navigator.clipboard only exists in secure contexts (HTTPS or localhost), not
// when a phone opens the LAN address over HTTP. There, copy from a hidden textarea.
function copyText(text) {
  if (navigator.clipboard) return navigator.clipboard.writeText(text);
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  const copied = document.execCommand("copy");
  area.remove();
  return copied ? Promise.resolve() : Promise.reject(new Error("copy failed"));
}

document.body.addEventListener("click", (event) => {
  const button = event.target.closest(".copy-code");
  if (!button) return;
  const code = button.closest(".code-block").querySelector("code").textContent;
  copyText(code)
    .then(
      () => (button.textContent = "Copied"),
      () => (button.textContent = "Copy failed"),
    )
    // Only once the result shows: writeText can wait on a permission prompt.
    .then(() => {
      clearTimeout(button.resetTimer);
      button.resetTimer = setTimeout(() => {
        button.textContent = "Copy";
      }, 2000);
    });
});

// --- no new requests while a reply is being generated ---

// The server refuses them anyway (409); this keeps the controls from looking or
// acting usable. `inert` blocks mouse, touch and keyboard, unlike pointer-events.

function isBusy() {
  return document.querySelector(".msg.pending, .msg.streaming") !== null;
}

function syncBusyState() {
  const busy = isBusy();
  document.querySelectorAll(".msg .actions, .free-memory").forEach((element) => {
    element.inert = busy;
  });
  // While a reply is generated, Stop takes Send's place. If the button being
  // hidden has keyboard focus, hand it to the one that replaces it.
  const focused = document.activeElement;
  sendButton.hidden = busy;
  stopButton.hidden = !busy;
  if (busy && (focused === sendButton || sendHadFocus)) stopButton.focus();
  if (!busy && focused === stopButton) sendButton.focus();
  if (busy) sendHadFocus = false;
}

// Fires after every swap, including new turns, thread redraws and the final
// `done` swap that replaces a streamed message.
document.body.addEventListener("htmx:afterSettle", syncBusyState);
syncBusyState();

// --- system prompt and parameters: saved only with their Save buttons ---

// A field's defaultValue (its server-rendered value) is the saved one, so "unsaved"
// means some field's value differs from it. The fields are never swapped out,
// which keeps the panels open and the cursor in place.

function trackSaving(form) {
  const fields = [...form.querySelectorAll("textarea, input")];
  const save = form.querySelector("button[type=submit]");
  const status = form.querySelector(".save-status");
  const unsavedMark = form.closest("details").querySelector(".unsaved-mark");
  // One save at a time: while one is in flight, Save stays disabled even if the user
  // keeps editing, so `sent` always belongs to the request that is answering.
  let saving = false;
  let sent = [];
  let statusTimer;

  function showStatus(text, clearAfterMs = 0) {
    clearTimeout(statusTimer);
    status.textContent = text;
    if (clearAfterMs) statusTimer = setTimeout(() => showStatus(""), clearAfterMs);
  }

  function sync() {
    const unsaved = fields.some((field) => field.value !== field.defaultValue);
    save.disabled = saving || !unsaved;
    unsavedMark.hidden = !unsaved;
  }

  form.addEventListener("input", () => {
    showStatus("");
    sync();
  });

  form.addEventListener("htmx:beforeRequest", () => {
    sent = fields.map((field) => field.value);
    // Disabling a focused button drops focus to <body>, so go back to the fields first.
    if (document.activeElement === save) fields[0].focus();
    saving = true;
    sync();
  });

  form.addEventListener("htmx:afterRequest", (event) => {
    saving = false;
    if (event.detail.successful) {
      // The user may have kept editing, so the sent values, not the current ones, are saved.
      fields.forEach((field, i) => (field.defaultValue = sent[i]));
      if (fields.every((field, i) => field.value === sent[i])) showStatus("Saved", 2000);
    } else {
      showStatus("Not saved");
    }
    sync();
  });

  // The browser may restore unsaved values on reload.
  sync();
}

const promptForm = document.getElementById("system-prompt-form");
const promptInput = promptForm.querySelector("textarea");
trackSaving(promptForm);

// Ctrl/Cmd+Enter saves; plain Enter is a new line.
promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault();
    if (!promptForm.querySelector("button[type=submit]").disabled) promptForm.requestSubmit();
  }
});

// Enter in a parameter field saves, as in any form.
const parametersForm = document.getElementById("parameters-form");
const parameterFields = [...parametersForm.querySelectorAll("input")];
trackSaving(parametersForm);

parametersForm.querySelector(".clear-parameters").addEventListener("click", () => {
  parameterFields.forEach((field) => (field.value = ""));
  // Setting values from script fires no event, so announce the change.
  parametersForm.dispatchEvent(new Event("input"));
});

// A blank field leaves its parameter to the model, so the placeholder shows the
// model's own value. Switching models swaps #model-defaults out of band.
function showModelDefaults() {
  const defaults = JSON.parse(document.getElementById("model-defaults").dataset.defaults);
  parameterFields.forEach((field) => {
    field.placeholder = field.name in defaults ? `default (${defaults[field.name]})` : "default";
  });
}

document.body.addEventListener("htmx:afterSettle", showModelDefaults);
showModelDefaults();

// --- free memory: the result shows briefly under the top bar ---

const memoryStatus = document.getElementById("memory-status");
let memoryStatusTimer;

document.querySelector(".free-memory").addEventListener("htmx:afterRequest", (event) => {
  // The server answers every outcome with a status text; this covers not reaching it.
  if (!event.detail.successful) memoryStatus.textContent = "Could not reach SimpleChat";
  clearTimeout(memoryStatusTimer);
  memoryStatusTimer = setTimeout(() => {
    memoryStatus.textContent = "";
  }, 5000);
});

// --- collapsible sidebar and top bar ---

// On wide screens the sidebar collapses (`sidebar-collapsed` on <html>); on small
// ones it is a drawer (`sidebar-open` on <body>, closed on every page load). The
// top bar hides on any screen (`topbar-hidden` on <html>). The <html> classes are
// remembered per browser, and chat.html's <head> restores them before first paint.

const root = document.documentElement;
const sidebar = document.getElementById("sidebar");
const wideScreen = window.matchMedia("(min-width: 768px)");

function toggleRemembered(state) {
  const on = root.classList.toggle(state);
  try {
    if (on) localStorage.setItem(`simplechat:${state}`, "1");
    else localStorage.removeItem(`simplechat:${state}`);
  } catch {
    // Storage can be unavailable (e.g. blocked by the browser); keep it for this page.
  }
}

// Decided from the state classes: the sidebar only turns `visibility: hidden` once
// its slide-out transition ends.
function sidebarShown() {
  return wideScreen.matches
    ? !root.classList.contains("sidebar-collapsed")
    : document.body.classList.contains("sidebar-open");
}

function toggleSidebar() {
  const focusInside = sidebar.contains(document.activeElement);
  if (wideScreen.matches) toggleRemembered("sidebar-collapsed");
  else document.body.classList.toggle("sidebar-open");
  // Focus left in the sidebar would be stranded once it hides, so hand it to the
  // button that opens it again.
  if (focusInside && !sidebarShown()) focusFirstVisible(".sidebar-opener");
}

// Pressing the backdrop would otherwise move focus out of the drawer to <body>
// before its click closes the drawer, so toggleSidebar() could not see it.
document.querySelector(".backdrop").addEventListener("mousedown", (event) => {
  event.preventDefault();
});

function syncToggles() {
  const topbarShown = !root.classList.contains("topbar-hidden");
  document.querySelectorAll("button[data-sidebar-toggle]").forEach((button) => {
    button.setAttribute("aria-expanded", sidebarShown());
  });
  document.querySelectorAll("button[data-topbar-toggle]").forEach((button) => {
    button.setAttribute("aria-expanded", topbarShown);
  });
}

function focusFirstVisible(selector, except = null) {
  const target = [...document.querySelectorAll(selector)].find(
    (element) => element !== except && element.checkVisibility({ visibilityProperty: true }),
  );
  target?.focus();
}

// A toggle usually hides itself, so hand keyboard focus to the one now shown.
function moveFocus(from, selector) {
  if (document.activeElement === from) focusFirstVisible(selector, from);
}

function bindToggles(selector, toggle) {
  document.querySelectorAll(selector).forEach((element) => {
    element.addEventListener("click", () => {
      toggle();
      syncToggles();
      moveFocus(element, `button${selector}`);
    });
  });
}

bindToggles("[data-sidebar-toggle]", toggleSidebar);
bindToggles("[data-topbar-toggle]", () => toggleRemembered("topbar-hidden"));
wideScreen.addEventListener("change", syncToggles);
syncToggles();
