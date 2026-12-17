import { api, el } from "./ui.js";

export function setupModelRegistry(selectModel) {
  const dialog = el("model-dialog");
  const form = el("model-registration");
  const message = el("registration-error");
  const submit = el("register-model");
  el("add-model").onclick = () => {
    message.hidden = true;
    dialog.showModal();
  };
  el("close-model-dialog").onclick = () => dialog.close();
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    message.hidden = true;
    submit.disabled = true;
    submit.textContent = "正在校验权重…";
    try {
      const model = await api("models", Object.fromEntries(new FormData(form)));
      await selectModel(model.id);
      form.reset();
      dialog.close();
    } catch (error) {
      message.textContent = error.message;
      message.hidden = false;
    } finally {
      submit.disabled = false;
      submit.textContent = "添加并选择";
    }
  };
}
