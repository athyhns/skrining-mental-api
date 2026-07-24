// TODO: SESUAIKAN -- ganti dengan URL service Render kamu.
// Formatnya: https://nama-service-kamu.onrender.com/predict
const API_URL = "https://nama-service-kamu.onrender.com/predict";

function doGet(e) {
  return HtmlService.createHtmlOutputFromFile("index")
    .setTitle("AI Skrining Kesehatan Mental")
    .addMetaTag("viewport", "width=device-width, initial-scale=1");
}

/**
 * Dipanggil dari frontend lewat google.script.run.analyzeText(text)
 */
function analyzeText(text) {
  if (!text || text.trim() === "") {
    return { error: "Teks tidak boleh kosong." };
  }

  const payload = { text: text };

  const options = {
    method: "post",
    contentType: "application/json",
    payload: JSON.stringify(payload),
    muteHttpExceptions: true,
  };

  try {
    const response = UrlFetchApp.fetch(API_URL, options);
    const result = JSON.parse(response.getContentText());
    return result;
  } catch (err) {
    return { error: "Gagal menghubungi API model: " + err.message + " (kalau ini request pertama setelah lama idle, coba lagi setelah beberapa detik -- server Render lagi \"bangun\" dari sleep)" };
  }
}
