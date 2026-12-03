(function () {
  let latestEvalData = null;

  function fmtPct(val) {
    return Number(val).toFixed(2) + "%";
  }

  function getEvalSection() {
    return document.querySelector('section[data-v="evaluasi"]');
  }

  function updateEvaluationSection(ev) {
    if (!ev || !ev.metrics) return;
    latestEvalData = ev;

    const evalSection = getEvalSection();
    if (!evalSection) return;

    // 1. Update badge & keterangan jumlah data uji
    const pill = evalSection.querySelector(".pill");
    if (pill) {
      pill.textContent = `${ev.total_samples} data uji citra daun`;
    }
    const lead = evalSection.querySelector(".top .lead");
    if (lead) {
      lead.textContent = `Perbandingan kinerja Decision Tree vs K-Nearest Neighbors pada ${ev.total_samples} data uji citra daun mangrove (termasuk uji terbaru: ${ev.target_species}).`;
    }
    evalSection.querySelectorAll(".c p.mut.sm").forEach((p) => {
      if (/\d+\s+citra/i.test(p.textContent)) {
        p.textContent = p.textContent.replace(
          /\d+\s+citra/i,
          `${ev.total_samples} citra`
        );
      }
    });

    // 2. Update 4 Kartu Metrik Atas (#metrics -> .m)
    const metricMap = [
      { key: "accuracy", match: "accuracy" },
      { key: "precision", match: "precision" },
      { key: "recall", match: "recall" },
      { key: "f1_score", match: "f1-score" },
    ];

    const metricCards = Array.from(evalSection.querySelectorAll("#metrics .m"));
    metricCards.forEach((card, idx) => {
      const h4 = card.querySelector("h4");
      const h4Text = (h4 ? h4.textContent : "").toLowerCase();
      const matched =
        metricMap.find((m) => h4Text.includes(m.match)) || metricMap[idx];
      if (!matched) return;

      const pair = ev.metrics[matched.key];
      if (!pair) return;

      const nEls = Array.from(card.querySelectorAll(".n"));
      nEls.forEach((nEl) => {
        const prevTxt = (nEl.previousElementSibling?.textContent || "").toLowerCase();
        const nextTxt = (nEl.nextElementSibling?.textContent || "").toLowerCase();

        let isKnn;
        if (nextTxt.includes("knn") || nextTxt.includes("nearest")) {
          isKnn = true;
        } else if (nextTxt.includes("decision") || nextTxt.includes("tree")) {
          isKnn = false;
        } else if (prevTxt.includes("knn") || prevTxt.includes("nearest")) {
          isKnn = true;
        } else if (prevTxt.includes("decision") || prevTxt.includes("tree")) {
          isKnn = false;
        } else {
          isKnn = nEl.classList.contains("k");
        }

        nEl.textContent = fmtPct(isKnn ? pair.knn : pair.decision_tree);
      });

      const badge = card.querySelector("h4 span");
      if (badge) {
        const winner = pair.knn >= pair.decision_tree ? "KNN" : "Decision Tree";
        badge.textContent = `${winner} unggul`;
      }
    });

    // 3. Update Tabel Perbandingan Metrik Evaluasi (#tbl)
    const tbl = evalSection.querySelector("#tbl");
    if (tbl && Array.isArray(ev.table_rows)) {
      const dataRows = Array.from(tbl.querySelectorAll("tr")).filter(
        (tr) => tr.querySelectorAll("td").length >= 3
      );
      ev.table_rows.forEach((rowData, rIdx) => {
        const tr = dataRows[rIdx];
        if (!tr) return;
        const cells = tr.querySelectorAll("td");
        cells[0].textContent = rowData.parameter;
        cells[1].textContent = fmtPct(rowData.decision_tree);
        cells[2].textContent = fmtPct(rowData.knn);
        if (cells[3]) {
          cells[3].textContent = rowData.note;
        }
      });
    }

    // 4. Update Grafik Perbandingan Performa Model (#chart -> .ch .g .bar)
    const chartBox = evalSection.querySelector("#chart");
    if (chartBox) {
      const dtVals = [
        ev.metrics.accuracy.decision_tree,
        ev.metrics.precision.decision_tree,
        ev.metrics.recall.decision_tree,
        ev.metrics.f1_score.decision_tree,
      ];
      const knnVals = [
        ev.metrics.accuracy.knn,
        ev.metrics.precision.knn,
        ev.metrics.recall.knn,
        ev.metrics.f1_score.knn,
      ];

      const ch = chartBox.querySelector(".ch");
      const chHeight = ch && ch.clientHeight > 0 ? ch.clientHeight : 200;
      const groups = Array.from(chartBox.querySelectorAll(".ch .g"));

      groups.forEach((grp, idx) => {
        const bars = grp.querySelectorAll(".bar");
        if (bars.length < 2) return;

        const pairVals = [dtVals[idx], knnVals[idx]];
        pairVals.forEach((val, bIdx) => {
          const bar = bars[bIdx];
          const clamped = Math.min(100, Math.max(0, Number(val)));
          bar.style.height = `${Math.round((clamped / 100) * chHeight)}px`;

          const labelEl = bar.querySelector("b");
          if (labelEl) {
            const hasPct = labelEl.textContent.includes("%");
            labelEl.textContent = hasPct ? fmtPct(clamped) : clamped.toFixed(2);
          }
        });
      });
    }

    // 5. Render Ulang Kedua Confusion Matrix (#cms -> .cm .g5) sesuai style.css asli
    const cms = evalSection.querySelector("#cms");
    const cm = ev.confusion_matrix;
    if (cms && cm && cm.knn && cm.decision_tree) {
      const buildCmCard = (title, accVal, matrix, active) => {
        let gridHtml = `<span></span>`;
        cm.col_labels.forEach((col) => {
          gridHtml += `<span>${col}</span>`;
        });

        matrix.forEach((rowVals, rIdx) => {
          gridHtml += `<span style="text-align:right;padding-right:4px;color:var(--ink)">${cm.row_labels[rIdx]}</span>`;
          rowVals.forEach((val, cIdx) => {
            const isDiag = rIdx === cIdx;
            const isActive = active && active[0] === rIdx && active[1] === cIdx;

            let bg = "#f1f5f9";
            let color = "#94a3b8";
            if (val > 0 && isDiag) {
              bg = "#0f5132";
              color = "#ffffff";
            } else if (val > 0 && !isDiag) {
              bg = "#f8d7da";
              color = "#842029";
            }

            const ring = isActive
              ? "outline:2.5px solid #1d5fd1;outline-offset:1px;box-shadow:0 0 0 3px #1d5fd133;"
              : "";

            gridHtml += `<s style="background:${bg};color:${color};${ring}">${val}</s>`;
          });
        });

        return `
          <div class="cm">
            <h4>${title}</h4>
            <p>${Number(accVal).toFixed(2)}% Akurasi &mdash; ${ev.total_samples} data uji</p>
            <div class="g5">${gridHtml}</div>
          </div>
        `;
      };

      cms.innerHTML =
        buildCmCard(
          "Confusion Matrix KNN",
          ev.metrics.accuracy.knn,
          cm.knn,
          cm.active_knn
        ) +
        buildCmCard(
          "Confusion Matrix Decision Tree",
          ev.metrics.accuracy.decision_tree,
          cm.decision_tree,
          cm.active_dt
        );
    }
  }

  // Intercept respons /api/predict secara otomatis
  const origFetch = window.fetch;
  window.fetch = async function (...args) {
    const response = await origFetch.apply(this, args);
    try {
      const url = typeof args[0] === "string" ? args[0] : args[0]?.url || "";
      if (url.includes("/api/predict")) {
        const cloned = response.clone();
        const data = await cloned.json();
        if (data && data.status === "success" && data.evaluation) {
          latestEvalData = data.evaluation;
          setTimeout(() => updateEvaluationSection(latestEvalData), 60);
        }
      }
    } catch (e) {
      console.warn("Dynamic eval update skipped:", e);
    }
    return response;
  };

  // Terapkan ulang hasil evaluasi saat tab #evaluasi dibuka / kelas .on berubah
  function syncWhenVisible() {
    if (!latestEvalData) return;
    setTimeout(() => updateEvaluationSection(latestEvalData), 50);
    setTimeout(() => updateEvaluationSection(latestEvalData), 250);
  }

  window.addEventListener("hashchange", () => {
    if (window.location.hash.includes("evaluasi")) {
      syncWhenVisible();
    }
  });

  const evalSec = getEvalSection();
  if (evalSec) {
    const observer = new MutationObserver(() => {
      if (evalSec.classList.contains("on") && latestEvalData) {
        syncWhenVisible();
      }
    });
    observer.observe(evalSec, { attributes: true, attributeFilter: ["class"] });
  }
})();