const form = document.getElementById("ask-form");
const button = document.getElementById("ask-btn");
const statusEl = document.getElementById("status");
const answerEl = document.getElementById("answer");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  button.disabled = true;
  statusEl.hidden = false;
  statusEl.textContent = "Running the pipeline…";
  answerEl.hidden = true;

  const payload = {
    question: document.getElementById("question").value,
  };

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Request failed");
    }
    statusEl.hidden = true;
    answerEl.hidden = false;
    answerEl.textContent = data.answer;
  } catch (error) {
    statusEl.hidden = false;
    statusEl.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
