(function () {
  "use strict";

  var HISTORY_KEY = "sm_history_v1";
  var MAX_HISTORY = 10;

  // Deterministic mirror of server-side red-flag rules for immediate UI feedback.
  var RED_FLAG_SINGLE = {
    chest_pain: "Chest pain can be associated with urgent heart or lung conditions.",
    breathlessness: "Difficulty breathing can require prompt medical evaluation.",
    slurred_speech: "Slurred speech can be a warning sign of an acute neurological event.",
    weakness_of_one_body_side: "Weakness on one side of the body can be an urgent neurological sign.",
    altered_sensorium: "Confusion or altered consciousness requires urgent assessment.",
    coma: "Unconsciousness or coma is a medical emergency.",
    acute_liver_failure: "Acute liver failure is a life-threatening condition.",
    stomach_bleeding: "Stomach bleeding requires urgent medical attention.",
    blood_in_sputum: "Coughing up blood should be evaluated promptly by a clinician.",
    bloody_stool: "Blood in the stool can indicate gastrointestinal bleeding.",
    weakness_in_limbs: "Limb weakness can be a sign of an urgent neurological condition.",
    loss_of_balance: "Sudden loss of balance can indicate an acute neurological issue."
  };

  function editDistance(a, b) {
    if (a === b) return 0;
    if (!a.length) return b.length;
    if (!b.length) return a.length;
    var prev = new Array(b.length + 1);
    var curr = new Array(b.length + 1);
    for (var j = 0; j <= b.length; j++) prev[j] = j;
    for (var i = 1; i <= a.length; i++) {
      curr[0] = i;
      for (var k = 1; k <= b.length; k++) {
        var cost = a.charAt(i - 1) === b.charAt(k - 1) ? 0 : 1;
        curr[k] = Math.min(curr[k - 1] + 1, prev[k] + 1, prev[k - 1] + cost);
      }
      var tmp = prev;
      prev = curr;
      curr = tmp;
    }
    return prev[b.length];
  }

  function fuzzyScore(item, query) {
    if (!query) return 1;
    var q = query.toLowerCase().replace(/[_-]+/g, " ").trim();
    if (!q) return 1;

    var label = item.label.toLowerCase();
    var raw = item.name.toLowerCase().replace(/_/g, " ");
    var cat = (item.category_short || "").toLowerCase();

    if (label === q || raw === q) return 100;
    if (label.indexOf(q) === 0 || raw.indexOf(q) === 0) return 90;
    if (label.indexOf(q) !== -1 || raw.indexOf(q) !== -1) return 75;
    if (cat.indexOf(q) !== -1) return 40;

    // Token-level typo tolerance (Levenshtein distance <= 2 for words >= 4 chars)
    var qTokens = q.split(/\s+/);
    var words = (label + " " + raw).split(/[\s/(),]+/).filter(Boolean);
    var totalTokenScore = 0;
    for (var i = 0; i < qTokens.length; i++) {
      var qt = qTokens[i];
      if (!qt) continue;
      var bestForToken = 0;
      for (var w = 0; w < words.length; w++) {
        var word = words[w];
        if (word.indexOf(qt) !== -1) {
          bestForToken = Math.max(bestForToken, 60);
        } else if (qt.length >= 3) {
          var prefix = word.slice(0, Math.min(word.length, qt.length + 1));
          var dist = editDistance(qt, prefix);
          var maxDist = qt.length >= 5 ? 2 : 1;
          if (dist <= maxDist) {
            bestForToken = Math.max(bestForToken, 50 - dist * 12);
          }
        }
      }
      if (bestForToken === 0) return 0;
      totalTokenScore += bestForToken;
    }
    return totalTokenScore / qTokens.length;
  }

  function loadCatalog() {
    var el = document.getElementById("symptom-catalog-data");
    if (!el) return [];
    try {
      return JSON.parse(el.textContent || "[]");
    } catch (e) {
      return [];
    }
  }

  function loadHistory() {
    try {
      var raw = localStorage.getItem(HISTORY_KEY);
      var parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) {
      return [];
    }
  }

  function saveHistory(items) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY)));
    } catch (e) {
      // Ignore storage quota errors
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    var catalog = loadCatalog();
    if (!catalog.length) return;

    var byName = {};
    catalog.forEach(function (item) {
      byName[item.name] = item;
    });

    var state = {
      selected: [],
      category: "all",
      query: "",
      lastPrediction: null,
      isLoading: false
    };

    var searchInput = document.getElementById("symptom-search");
    var searchClearBtn = document.getElementById("search-clear-btn");
    var resetSearchBtn = document.getElementById("reset-search-btn");
    var catTabs = document.querySelectorAll(".cat-tab");
    var gridEl = document.getElementById("symptom-grid");
    var emptySearchEl = document.getElementById("symptom-empty-search");
    var visibleBadge = document.getElementById("visible-count-badge");

    var chipsEl = document.getElementById("selected-chips");
    var counterEl = document.getElementById("selected-counter");
    var mobileCounterEl = document.getElementById("mobile-selected-counter");
    var fewHintEl = document.getElementById("few-symptoms-hint");
    var clearBtn = document.getElementById("clear-symptoms-btn");
    var predictBtn = document.getElementById("predict-btn");
    var mobilePredictBtn = document.getElementById("mobile-predict-btn");

    var redFlagBanner = document.getElementById("red-flag-banner");
    var redFlagReasonsEl = document.getElementById("red-flag-reasons");

    var resultsEmptyEl = document.getElementById("results-empty");
    var resultsLoadingEl = document.getElementById("results-loading");
    var resultsBodyEl = document.getElementById("results-body");
    var exportActionsEl = document.getElementById("export-actions");
    var inconclusiveBanner = document.getElementById("inconclusive-banner");
    var inconclusiveReasonEl = document.getElementById("inconclusive-reason");
    var predictionsListEl = document.getElementById("predictions-list");
    var explainTargetBadge = document.getElementById("explain-target-badge");
    var explainListEl = document.getElementById("explain-list");
    var narrowSectionEl = document.getElementById("narrow-section");
    var narrowListEl = document.getElementById("narrow-list");
    var printSymptomsEl = document.getElementById("print-symptoms-list");

    var copyBtn = document.getElementById("copy-summary-btn");
    var printBtn = document.getElementById("print-pdf-btn");
    var historyListEl = document.getElementById("history-list");
    var clearHistoryBtn = document.getElementById("clear-history-btn");
    var compareCardEl = document.getElementById("compare-card");
    var compareGridEl = document.getElementById("compare-grid");
    var closeCompareBtn = document.getElementById("close-compare-btn");

    function updateRedFlagPreview() {
      var selectedSet = {};
      state.selected.forEach(function (s) {
        selectedSet[s] = true;
      });
      var reasons = [];
      state.selected.forEach(function (s) {
        if (RED_FLAG_SINGLE[s]) {
          var label = byName[s] ? byName[s].label : s;
          reasons.push(label + ": " + RED_FLAG_SINGLE[s]);
        }
      });
      if (selectedSet.high_fever && (selectedSet.stiff_neck || selectedSet["toxic_look_(typhos)"])) {
        reasons.push("High fever combined with stiff neck or severe systemic illness can be urgent.");
      }
      if (selectedSet.fast_heart_rate && (selectedSet.dizziness || selectedSet.sweating || selectedSet.palpitations)) {
        reasons.push("Fast heart rate paired with dizziness, sweating, or palpitations warrants prompt care.");
      }
      if (selectedSet.vomiting && selectedSet.dehydration && selectedSet.sunken_eyes) {
        reasons.push("Persistent vomiting with dehydration signs can become urgent quickly.");
      }
      if (selectedSet.yellowish_skin && selectedSet.yellowing_of_eyes && selectedSet.distention_of_abdomen) {
        reasons.push("Yellowing of skin/eyes with abdominal swelling requires prompt medical evaluation.");
      }

      renderRedFlagBanner(reasons.length > 0, reasons);
    }

    function renderRedFlagBanner(active, reasons) {
      if (!redFlagBanner || !redFlagReasonsEl) return;
      redFlagBanner.hidden = !active;
      redFlagReasonsEl.innerHTML = "";
      if (active && Array.isArray(reasons)) {
        reasons.forEach(function (r) {
          var li = document.createElement("li");
          li.textContent = r;
          redFlagReasonsEl.appendChild(li);
        });
      }
    }

    function renderGrid() {
      var matches = [];
      catalog.forEach(function (item) {
        if (state.category !== "all" && item.category !== state.category) {
          return;
        }
        var score = fuzzyScore(item, state.query);
        if (score > 0) {
          matches.push({ item: item, score: score });
        }
      });

      if (state.query.trim()) {
        matches.sort(function (a, b) {
          return b.score - a.score;
        });
      }

      visibleBadge.textContent = matches.length + " shown";
      gridEl.innerHTML = "";
      emptySearchEl.hidden = matches.length > 0;

      var selectedSet = {};
      state.selected.forEach(function (s) {
        selectedSet[s] = true;
      });

      var fragment = document.createDocumentFragment();
      matches.forEach(function (entry) {
        var item = entry.item;
        var isSelected = Boolean(selectedSet[item.name]);
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "symptom-pill" + (isSelected ? " is-selected" : "");
        btn.setAttribute("aria-pressed", String(isSelected));
        btn.setAttribute("data-symptom", item.name);

        var labelSpan = document.createElement("span");
        labelSpan.className = "symptom-pill-label";
        labelSpan.textContent = item.label;

        var metaSpan = document.createElement("span");
        metaSpan.className = "symptom-pill-cat";
        metaSpan.textContent = item.category_short;

        btn.appendChild(labelSpan);
        btn.appendChild(metaSpan);
        fragment.appendChild(btn);
      });
      gridEl.appendChild(fragment);
    }

    function renderSelected() {
      var count = state.selected.length;
      var countText = count + " selected";
      counterEl.textContent = countText;
      if (mobileCounterEl) mobileCounterEl.textContent = countText;

      clearBtn.disabled = count === 0;
      predictBtn.disabled = count === 0 || state.isLoading;
      if (mobilePredictBtn) mobilePredictBtn.disabled = count === 0 || state.isLoading;
      fewHintEl.hidden = !(count > 0 && count < 3);

      chipsEl.innerHTML = "";
      if (count === 0) {
        var p = document.createElement("p");
        p.className = "empty-chips-hint";
        p.textContent = "Tap symptoms on the left or choose a quick demo above.";
        chipsEl.appendChild(p);
      } else {
        var frag = document.createDocumentFragment();
        state.selected.forEach(function (name) {
          var item = byName[name];
          var label = item ? item.label : name;
          var chip = document.createElement("span");
          chip.className = "selected-chip";

          var text = document.createElement("span");
          text.textContent = label;

          var rmBtn = document.createElement("button");
          rmBtn.type = "button";
          rmBtn.className = "chip-remove";
          rmBtn.setAttribute("data-remove-symptom", name);
          rmBtn.setAttribute("aria-label", "Remove " + label);
          rmBtn.textContent = "×";

          chip.appendChild(text);
          chip.appendChild(rmBtn);
          frag.appendChild(chip);
        });
        chipsEl.appendChild(frag);
      }

      updateRedFlagPreview();
    }

    function toggleSymptom(name) {
      var idx = state.selected.indexOf(name);
      if (idx === -1) {
        state.selected.push(name);
      } else {
        state.selected.splice(idx, 1);
      }
      renderSelected();
      renderGrid();
    }

    function setSymptoms(list) {
      var unique = [];
      var seen = {};
      list.forEach(function (name) {
        if (byName[name] && !seen[name]) {
          seen[name] = true;
          unique.push(name);
        }
      });
      state.selected = unique;
      renderSelected();
      renderGrid();
    }

    function renderPredictionResults(data) {
      state.lastPrediction = data;
      resultsEmptyEl.hidden = true;
      resultsLoadingEl.hidden = true;
      resultsBodyEl.hidden = false;
      exportActionsEl.hidden = false;

      if (printSymptomsEl) {
        printSymptomsEl.textContent = (data.selected_symptoms || [])
          .map(function (s) {
            return s.label;
          })
          .join(", ");
      }

      renderRedFlagBanner(Boolean(data.red_flag), data.red_flag_reasons || []);

      if (data.inconclusive) {
        inconclusiveBanner.hidden = false;
        inconclusiveReasonEl.textContent =
          (data.inconclusive_reason || "") +
          " Add more symptoms or review the lower-confidence candidate scores below.";
      } else {
        inconclusiveBanner.hidden = true;
      }

      predictionsListEl.innerHTML = "";
      (data.results || []).forEach(function (item, index) {
        var li = document.createElement("li");
        li.className = "prediction-item" + (index === 0 && !data.inconclusive ? " is-top" : "");

        var rowTop = document.createElement("div");
        rowTop.className = "prediction-row-top";

        var nameWrap = document.createElement("div");
        nameWrap.className = "prediction-name-wrap";

        var rankSpan = document.createElement("span");
        rankSpan.className = "prediction-rank";
        rankSpan.textContent = "#" + (index + 1);

        var titleSpan = document.createElement("strong");
        titleSpan.className = "prediction-disease";
        titleSpan.textContent = item.disease;

        nameWrap.appendChild(rankSpan);
        nameWrap.appendChild(titleSpan);

        var scoreWrap = document.createElement("div");
        scoreWrap.className = "prediction-score-wrap";
        var scoreVal = document.createElement("span");
        scoreVal.className = "prediction-score-val";
        scoreVal.textContent = item.score_pct.toFixed(1) + "%";
        var scoreLbl = document.createElement("span");
        scoreLbl.className = "prediction-score-lbl";
        scoreLbl.textContent = "model match score";
        scoreWrap.appendChild(scoreVal);
        scoreWrap.appendChild(scoreLbl);

        rowTop.appendChild(nameWrap);
        rowTop.appendChild(scoreWrap);

        var track = document.createElement("div");
        track.className = "score-bar-track";
        var fill = document.createElement("div");
        fill.className = "score-bar-fill" + (data.inconclusive ? " is-uncertain" : "");
        fill.style.width = "0%";
        track.appendChild(fill);
        requestAnimationFrame(function () {
          fill.style.width = Math.max(2, Math.min(100, item.score_pct)) + "%";
        });

        var desc = document.createElement("p");
        desc.className = "disease-desc";
        var badge = document.createElement("span");
        badge.className = "info-tag";
        badge.textContent = item.info_label || "General information, not medical advice";
        desc.appendChild(badge);
        desc.appendChild(document.createTextNode(" " + item.description));

        li.appendChild(rowTop);
        li.appendChild(track);
        li.appendChild(desc);
        predictionsListEl.appendChild(li);
      });

      // Explainability
      var exp = data.explanation || {};
      explainTargetBadge.textContent = exp.target_disease || "";
      explainListEl.innerHTML = "";
      var contribs = exp.contributions || [];
      var maxAbs = 0.001;
      contribs.forEach(function (c) {
        maxAbs = Math.max(maxAbs, Math.abs(c.contribution));
      });
      contribs.forEach(function (c) {
        var li = document.createElement("li");
        li.className = "explain-item";

        var label = document.createElement("span");
        label.className = "explain-label";
        label.textContent = c.label;

        var barWrap = document.createElement("div");
        barWrap.className = "explain-bar-wrap";
        var bar = document.createElement("div");
        bar.className = "explain-bar " + (c.contribution >= 0 ? "is-pos" : "is-neg");
        bar.style.width = Math.max(6, Math.round((Math.abs(c.contribution) / maxAbs) * 100)) + "%";
        barWrap.appendChild(bar);

        var val = document.createElement("span");
        val.className = "explain-val " + (c.contribution >= 0 ? "is-pos" : "is-neg");
        val.textContent = (c.contribution >= 0 ? "+" : "") + c.contribution.toFixed(2);

        li.appendChild(label);
        li.appendChild(barWrap);
        li.appendChild(val);
        explainListEl.appendChild(li);
      });

      // Narrow it down suggestions
      var suggestions = data.suggested_next_symptoms || [];
      narrowListEl.innerHTML = "";
      if (suggestions.length > 0) {
        narrowSectionEl.hidden = false;
        suggestions.forEach(function (s) {
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "narrow-chip";
          btn.setAttribute("data-add-symptom", s.name);

          var main = document.createElement("span");
          main.className = "narrow-chip-main";
          main.textContent = "+ " + s.label;

          var sub = document.createElement("span");
          sub.className = "narrow-chip-sub";
          sub.textContent = "Favors " + s.favors;

          btn.appendChild(main);
          btn.appendChild(sub);
          narrowListEl.appendChild(btn);
        });
      } else {
        narrowSectionEl.hidden = true;
      }
    }

    function addToHistory(data) {
      var entries = loadHistory();
      var entry = {
        id: String(Date.now()),
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        symptoms: (data.selected_symptoms || []).map(function (s) {
          return s.name;
        }),
        symptomLabels: (data.selected_symptoms || []).map(function (s) {
          return s.label;
        }),
        inconclusive: Boolean(data.inconclusive),
        red_flag: Boolean(data.red_flag),
        results: (data.results || []).slice(0, 5).map(function (r) {
          return { disease: r.disease, score_pct: r.score_pct };
        })
      };
      entries.unshift(entry);
      saveHistory(entries);
      renderHistory();
    }

    function renderHistory() {
      var entries = loadHistory();
      historyListEl.innerHTML = "";
      clearHistoryBtn.hidden = entries.length === 0;

      if (entries.length === 0) {
        var emptyLi = document.createElement("li");
        emptyLi.className = "history-empty";
        emptyLi.textContent = "No recent predictions saved yet.";
        historyListEl.appendChild(emptyLi);
        return;
      }

      entries.forEach(function (entry) {
        var li = document.createElement("li");
        li.className = "history-item";

        var info = document.createElement("div");
        info.className = "history-info";
        var topRes = entry.results && entry.results[0] ? entry.results[0] : null;
        var title = document.createElement("strong");
        title.textContent = topRes
          ? topRes.disease + " (" + topRes.score_pct.toFixed(1) + "%)"
          : "Prediction";
        if (entry.inconclusive) {
          title.textContent += " · Unsure";
        }
        var meta = document.createElement("span");
        meta.className = "history-meta";
        meta.textContent =
          entry.timestamp +
          " · " +
          entry.symptoms.length +
          " symptom" +
          (entry.symptoms.length === 1 ? "" : "s") +
          ": " +
          (entry.symptomLabels || entry.symptoms).slice(0, 3).join(", ") +
          (entry.symptoms.length > 3 ? "..." : "");

        info.appendChild(title);
        info.appendChild(meta);

        var actions = document.createElement("div");
        actions.className = "history-actions";

        var reloadBtn = document.createElement("button");
        reloadBtn.type = "button";
        reloadBtn.className = "btn btn-ghost btn-xs";
        reloadBtn.setAttribute("data-history-load", entry.id);
        reloadBtn.textContent = "Load";

        var cmpBtn = document.createElement("button");
        cmpBtn.type = "button";
        cmpBtn.className = "btn btn-outline btn-xs";
        cmpBtn.setAttribute("data-history-compare", entry.id);
        cmpBtn.textContent = "Compare";
        cmpBtn.disabled = !state.lastPrediction;

        actions.appendChild(reloadBtn);
        actions.appendChild(cmpBtn);

        li.appendChild(info);
        li.appendChild(actions);
        historyListEl.appendChild(li);
      });
    }

    function openComparison(historyEntry) {
      if (!state.lastPrediction || !historyEntry) return;
      compareGridEl.innerHTML = "";

      function buildCol(title, symptomLabels, results, inconclusive) {
        var col = document.createElement("div");
        col.className = "compare-col";
        var h3 = document.createElement("h3");
        h3.textContent = title + (inconclusive ? " (Unsure)" : "");
        var symP = document.createElement("p");
        symP.className = "micro-note";
        symP.textContent = "Symptoms (" + symptomLabels.length + "): " + symptomLabels.join(", ");
        var ul = document.createElement("ul");
        ul.className = "compare-list";
        results.slice(0, 5).forEach(function (r) {
          var li = document.createElement("li");
          var spanName = document.createElement("span");
          spanName.textContent = r.disease;
          var spanVal = document.createElement("strong");
          spanVal.textContent = r.score_pct.toFixed(1) + "%";
          li.appendChild(spanName);
          li.appendChild(spanVal);
          ul.appendChild(li);
        });
        col.appendChild(h3);
        col.appendChild(symP);
        col.appendChild(ul);
        return col;
      }

      var currentLabels = (state.lastPrediction.selected_symptoms || []).map(function (s) {
        return s.label;
      });
      compareGridEl.appendChild(
        buildCol("Current Result", currentLabels, state.lastPrediction.results || [], state.lastPrediction.inconclusive)
      );
      compareGridEl.appendChild(
        buildCol(
          "Saved (" + historyEntry.timestamp + ")",
          historyEntry.symptomLabels || historyEntry.symptoms,
          historyEntry.results || [],
          historyEntry.inconclusive
        )
      );

      compareCardEl.hidden = false;
      compareCardEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    function runPrediction() {
      if (state.selected.length === 0 || state.isLoading) return;
      state.isLoading = true;
      renderSelected();
      resultsEmptyEl.hidden = true;
      resultsBodyEl.hidden = true;
      resultsLoadingEl.hidden = false;

      fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symptoms: state.selected, top_k: 5 })
      })
        .then(function (resp) {
          return resp.json().then(function (json) {
            return { ok: resp.ok, status: resp.status, data: json };
          });
        })
        .then(function (res) {
          if (!res.ok) {
            throw new Error(res.data && res.data.error ? res.data.error : "Prediction request failed.");
          }
          renderPredictionResults(res.data);
          addToHistory(res.data);
        })
        .catch(function (err) {
          resultsLoadingEl.hidden = true;
          resultsEmptyEl.hidden = Boolean(state.lastPrediction);
          resultsBodyEl.hidden = !state.lastPrediction;
          window.SMToast(err.message || "Unable to compute prediction.", "error");
        })
        .finally(function () {
          state.isLoading = false;
          renderSelected();
        });
    }

    // Event bindings
    searchInput.addEventListener("input", function () {
      state.query = searchInput.value || "";
      searchClearBtn.hidden = !state.query;
      renderGrid();
    });

    searchClearBtn.addEventListener("click", function () {
      searchInput.value = "";
      state.query = "";
      searchClearBtn.hidden = true;
      renderGrid();
      searchInput.focus();
    });

    resetSearchBtn.addEventListener("click", function () {
      searchInput.value = "";
      state.query = "";
      state.category = "all";
      searchClearBtn.hidden = true;
      catTabs.forEach(function (t) {
        var active = t.getAttribute("data-category") === "all";
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      });
      renderGrid();
    });

    catTabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        state.category = tab.getAttribute("data-category") || "all";
        catTabs.forEach(function (t) {
          var active = t === tab;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", String(active));
        });
        renderGrid();
      });
    });

    gridEl.addEventListener("click", function (event) {
      var pill = event.target.closest("[data-symptom]");
      if (!pill) return;
      toggleSymptom(pill.getAttribute("data-symptom"));
    });

    chipsEl.addEventListener("click", function (event) {
      var rm = event.target.closest("[data-remove-symptom]");
      if (!rm) return;
      toggleSymptom(rm.getAttribute("data-remove-symptom"));
    });

    narrowListEl.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-add-symptom]");
      if (!btn) return;
      var sym = btn.getAttribute("data-add-symptom");
      if (state.selected.indexOf(sym) === -1) {
        state.selected.push(sym);
        renderSelected();
        renderGrid();
        runPrediction();
      }
    });

    clearBtn.addEventListener("click", function () {
      state.selected = [];
      renderSelected();
      renderGrid();
    });

    predictBtn.addEventListener("click", runPrediction);
    if (mobilePredictBtn) {
      mobilePredictBtn.addEventListener("click", runPrediction);
    }

    document.querySelectorAll(".demo-chip").forEach(function (btn) {
      btn.addEventListener("click", function () {
        try {
          var list = JSON.parse(btn.getAttribute("data-demo-symptoms") || "[]");
          setSymptoms(list);
          runPrediction();
        } catch (e) {
          window.SMToast("Failed to load demo profile.", "error");
        }
      });
    });

    copyBtn.addEventListener("click", function () {
      if (!state.lastPrediction) return;
      var d = state.lastPrediction;
      var lines = [
        "SymptomMatch ML — Educational Model Match Summary",
        "DISCLAIMER: " + d.disclaimer,
        "",
        "Selected symptoms (" + d.n_selected + "): " + d.selected_symptoms.map(function (s) { return s.label; }).join(", "),
        d.inconclusive ? "Status: Inconclusive — " + d.inconclusive_reason : "Status: Clear top match",
        "",
        "Top Model Match Scores (NOT probabilities or diagnoses):"
      ];
      (d.results || []).forEach(function (r, idx) {
        lines.push("  " + (idx + 1) + ". " + r.disease + " — " + r.score_pct.toFixed(1) + "%");
      });
      var text = lines.join("\n");

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () {
          window.SMToast("Educational summary copied to clipboard.", "info");
        }).catch(function () {
          window.SMToast("Could not access clipboard.", "error");
        });
      } else {
        var ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        window.SMToast("Educational summary copied to clipboard.", "info");
      }
    });

    printBtn.addEventListener("click", function () {
      if (!state.lastPrediction) return;
      window.print();
    });

    historyListEl.addEventListener("click", function (event) {
      var loadBtn = event.target.closest("[data-history-load]");
      var cmpBtn = event.target.closest("[data-history-compare]");
      var entries = loadHistory();
      if (loadBtn) {
        var targetId = loadBtn.getAttribute("data-history-load");
        var found = entries.find(function (e) { return e.id === targetId; });
        if (found) {
          setSymptoms(found.symptoms || []);
          runPrediction();
        }
      } else if (cmpBtn) {
        var cmpId = cmpBtn.getAttribute("data-history-compare");
        var foundCmp = entries.find(function (e) { return e.id === cmpId; });
        if (foundCmp) {
          openComparison(foundCmp);
        }
      }
    });

    clearHistoryBtn.addEventListener("click", function () {
      try {
        localStorage.removeItem(HISTORY_KEY);
      } catch (e) {}
      compareCardEl.hidden = true;
      renderHistory();
      window.SMToast("Browser prediction history cleared.", "info");
    });

    closeCompareBtn.addEventListener("click", function () {
      compareCardEl.hidden = true;
    });

    renderSelected();
    renderGrid();
    renderHistory();
  });
})();
