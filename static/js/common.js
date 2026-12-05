(function () {
  "use strict";

  var THEME_KEY = "sm_theme";
  var MODAL_ACK_KEY = "sm_disclaimer_ack";
  var LANG_KEY = "sm_lang";

  var UI_TRANSLATIONS = {
    hi: {
      brand_tag: "शैक्षणिक ML डेमो",
      nav_predictor: "लक्षण जांच (डेमो)",
      nav_model_info: "मॉडल जानकारी",
      nav_about: "परिचय",
      nav_safety: "शुरू करने से पहले",
      educational_badge: "चिकित्सा उपकरण नहीं",
      footer_read_notice: "सुरक्षा सूचना",
      footer_limitations: "मॉडल सीमाएं",
      modal_eyebrow: "महत्वपूर्ण सूचना",
      modal_title: "शुरू करने से पहले",
      modal_read_info: "मॉडल सीमाएं पढ़ें",
      modal_accept: "मैं समझता हूँ — आगे बढ़ें",
      hero_eyebrow: "CodeAlpha इंटर्नशिप प्रोजेक्ट · शैक्षणिक डेमो",
      hero_title: "लक्षणों से रोग मिलान स्कोर एक्सप्लोरर",
      hero_subtitle: "जानें कि Logistic Regression क्लासिफायर 132 बाइनरी लक्षणों को 41 लेबल्स के मॉडल मैच स्कोर में कैसे बदलता है। केवल सीखने के लिए — चिकित्सा निदान के लिए नहीं।",
      quick_demos_label: "त्वरित उदाहरण:",
      search_label: "132 लक्षणों में खोजें",
      search_placeholder: "लक्षण लिखें (जैसे itching, chest pain, high fever)...",
      categories_heading: "शरीर के हिस्से के अनुसार चुनें",
      selected_heading: "चयनित लक्षण",
      clear_all: "सभी हटाएं",
      predict_btn: "परिणाम देखें (Predict)",
      results_heading: "शीर्ष मॉडल मैच स्कोर",
      results_subnote: "मॉडल मैच स्कोर, चिकित्सा संभावना या निदान नहीं",
      why_heading: "यह परिणाम क्यों?",
      narrow_heading: "अंतर स्पष्ट करने के लिए",
      history_heading: "हालिया इतिहास (ब्राउज़र में सुरक्षित)",
      clear_history: "इतिहास मिटाएं",
      copy_summary: "सारांश कॉपी करें",
      download_pdf: "PDF डाउनलोड करें"
    }
  };

  function getStored(key) {
    try {
      return localStorage.getItem(key);
    } catch (e) {
      return null;
    }
  }

  function setStored(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch (e) {
      // Ignore storage errors in restricted modes
    }
  }

  // Toast utility
  window.SMToast = function showToast(message, type) {
    var container = document.getElementById("toast-container");
    if (!container) return;
    var toast = document.createElement("div");
    toast.className = "toast toast-" + (type || "info");
    toast.setAttribute("role", "status");
    toast.textContent = message;
    container.appendChild(toast);
    requestAnimationFrame(function () {
      toast.classList.add("is-visible");
    });
    setTimeout(function () {
      toast.classList.remove("is-visible");
      setTimeout(function () {
        if (toast.parentNode) toast.parentNode.removeChild(toast);
      }, 220);
    }, 3600);
  };

  // Theme toggle
  function initTheme() {
    var btn = document.getElementById("theme-toggle-btn");
    if (!btn) return;
    btn.addEventListener("click", function () {
      var current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      var next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      setStored(THEME_KEY, next);
    });
  }

  // Mobile nav toggle
  function initMobileNav() {
    var toggle = document.getElementById("mobile-nav-toggle");
    var nav = document.getElementById("primary-nav");
    if (!toggle || !nav) return;
    toggle.addEventListener("click", function () {
      var isOpen = nav.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", String(isOpen));
    });
  }

  // Disclaimer modal
  function initDisclaimerModal() {
    var modal = document.getElementById("disclaimer-modal");
    var acceptBtn = document.getElementById("modal-accept-btn");
    var closeX = document.getElementById("modal-close-x");
    var reopenBtn = document.getElementById("reopen-disclaimer-btn");
    var footerBtn = document.getElementById("footer-disclaimer-btn");
    if (!modal) return;

    var lastFocused = null;

    function openModal() {
      lastFocused = document.activeElement;
      modal.hidden = false;
      document.body.classList.add("modal-open");
      if (acceptBtn) acceptBtn.focus();
    }

    function closeModal(acknowledge) {
      modal.hidden = true;
      document.body.classList.remove("modal-open");
      if (acknowledge) {
        setStored(MODAL_ACK_KEY, "1");
      }
      if (lastFocused && typeof lastFocused.focus === "function") {
        lastFocused.focus();
      }
    }

    if (!getStored(MODAL_ACK_KEY)) {
      openModal();
    }

    if (acceptBtn) {
      acceptBtn.addEventListener("click", function () {
        closeModal(true);
      });
    }
    if (closeX) {
      closeX.addEventListener("click", function () {
        closeModal(true);
      });
    }
    if (reopenBtn) {
      reopenBtn.addEventListener("click", openModal);
    }
    if (footerBtn) {
      footerBtn.addEventListener("click", openModal);
    }
    modal.addEventListener("click", function (event) {
      if (event.target === modal) {
        closeModal(true);
      }
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !modal.hidden) {
        closeModal(true);
      }
    });
  }

  // Optional EN/HI UI label toggle (UI chrome only; medical content remains English)
  function initLangToggle() {
    var btn = document.getElementById("lang-toggle-btn");
    if (!btn) return;

    var originals = {};
    var nodes = document.querySelectorAll("[data-i18n]");
    nodes.forEach(function (el) {
      var key = el.getAttribute("data-i18n");
      if (key && !(key in originals)) {
        originals[key] = el.innerHTML;
      }
    });
    var placeholders = {};
    document.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
      var key = el.getAttribute("data-i18n-placeholder");
      if (key) placeholders[key] = el.getAttribute("placeholder") || "";
    });

    function applyLang(lang) {
      var dict = UI_TRANSLATIONS[lang] || null;
      document.querySelectorAll("[data-i18n]").forEach(function (el) {
        var key = el.getAttribute("data-i18n");
        if (dict && dict[key]) {
          el.textContent = dict[key];
        } else if (originals[key]) {
          el.innerHTML = originals[key];
        }
      });
      document.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
        var key = el.getAttribute("data-i18n-placeholder");
        if (dict && dict[key]) {
          el.setAttribute("placeholder", dict[key]);
        } else if (placeholders[key]) {
          el.setAttribute("placeholder", placeholders[key]);
        }
      });
      btn.textContent = lang === "hi" ? "हिं / EN" : "EN / हिं";
      btn.setAttribute("aria-pressed", String(lang === "hi"));
    }

    var current = getStored(LANG_KEY) === "hi" ? "hi" : "en";
    if (current === "hi") applyLang("hi");

    btn.addEventListener("click", function () {
      current = current === "hi" ? "en" : "hi";
      setStored(LANG_KEY, current);
      applyLang(current);
      if (current === "hi") {
        window.SMToast("UI labels switched to Hindi (medical terms stay in English).", "info");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTheme();
    initMobileNav();
    initDisclaimerModal();
    initLangToggle();
  });
})();
