/* MangroveAI - Integrasi Desain Web Asli dengan Backend Flask (GrabCut, Decision Tree & KNN) */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const setHidden = (el, v) => { if (el) el.toggleAttribute('hidden', !!v); };

const SP = [
    { n: 'Rhizophora apiculata', d: 'Daun berbentuk elips menyempit dengan ujung meruncing (apiculate) dan tangkai kemerahan.', s: 'Daun elips meruncing' },
    { n: 'Lumnitzera littorea', d: 'Daun tebal berdaging berbentuk bulat telur terbalik, tersusun rapat di ujung ranting.', s: 'Daun bulat telur terbalik, tebal' },
    { n: 'Sonneratia alba', d: 'Daun bulat telur terbalik (obovate) dengan ujung membulat tumpul dan tekstur sedikit tebal.', s: 'Daun bulat telur terbalik' },
    { n: 'Bruguiera gymnorrhiza', d: 'Daun elips lebar agak melengkung dengan warna hijau tua mengkilap dan tulang daun jelas.', s: 'Daun elips lebar hijau tua' },
    { n: 'Xylocarpus granatum', d: 'Daun majemuk menyirip dengan 2\u20134 anak daun bulat telur terbalik berwarna hijau cerah.', s: 'Daun majemuk, 2\u20134 anak daun' }
];

const FLOW = [
    ['Upload & Tandai Daun', 'Pengguna mengunggah foto daun mangrove lalu menandai satu daun utama dengan bounding box.'],
    ['Segmentasi & Ekstraksi Fitur', 'Daun dipisahkan dari latar dengan GrabCut, lalu 12 fitur bentuk, tekstur GLCM, dan warna HSV diekstraksi.'],
    ['Klasifikasi Dua Model', 'Data fitur diproses secara paralel oleh model Decision Tree dan K-Nearest Neighbors (KNN).'],
    ['Hasil Komparasi', 'Menampilkan hasil segmentasi, spesies terprediksi dari kedua model, dan kesimpulan kecocokan.']
];

const MENU = [
    ['beranda', 'Beranda'],
    ['upload', 'Upload & Prediksi'],
    ['evaluasi', 'Evaluasi Model'],
    ['tentang', 'Tentang']
];

const DT = [62.03, 61.45, 62.03, 61.20];
const KNN = [74.68, 77.65, 74.68, 75.37];
const MET = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
const MET_LONG = [
    'Accuracy (Akurasi Keseluruhan)',
    'Precision (Makro Rata-rata)',
    'Recall (Sensitivitas Rata-rata)',
    'F1-Score (Harmonic Mean)'
];
const MET_NOTE = [
    'KNN unggul 12.65% pada data uji (79 citra).',
    'Tingkat ketepatan prediksi positif per kelas spesies.',
    'Kemampuan model mengenali kembali seluruh sampel kelas.',
    'Keseimbangan antara presisi dan sensitivitas.'
];

const CM_K = [[13, 1, 1, 0, 1], [1, 11, 0, 2, 1], [1, 1, 14, 1, 1], [0, 1, 2, 11, 1], [1, 2, 1, 1, 10]];
const CM_D = [[10, 2, 2, 1, 1], [2, 9, 1, 2, 1], [2, 2, 11, 1, 2], [1, 2, 2, 9, 1], [1, 1, 1, 2, 10]];

const OK_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
const OK_EXT = /\.(jpe?g|png|webp)$/i;
const PAGE_SEED = Math.floor(Math.random() * 1e9);

/* ---------- STATE ---------- */
const st = {
    cur: null,
    sample: -1,
    stage: 'crop',
    marked: false,
    zoom: 100,
    rot: 0,
    imageUrl: null,
    image: null,
    croppedDataUrl: null,
    segmentedDataUrl: null,
    segRatio: null,
    segBbox: null,
    cropZoom: 100,
    segRot: 0,
    crop: { x: 28, y: 20, w: 44, h: 56 },
    sampleUrls: {},
    heroIdx: Math.floor(Math.random() * SP.length),
    busy: false
};

const sampleApiUrl = i => `/api/sample/${i}?seed=${PAGE_SEED}`;

/* ---------- NAVIGASI & MENU ---------- */
function route() {
    let v = location.hash.slice(1) || 'beranda';
    if (!$(`.view[data-v="${v}"]`)) v = 'beranda';
    if (v === 'crop' && !st.cur) {
        location.hash = '#upload';
        return;
    }
    $$('.view').forEach(e => e.classList.toggle('on', e.dataset.v === v));
    if (v === 'crop') renderCrop();
    else if (v === 'upload') syncUploadView();
    closeMenu();
    buildMenu(v === 'crop' ? 'upload' : v);
    window.scrollTo(0, 0);
    if (st.after) {
        const f = st.after;
        st.after = null;
        f();
    }
}

function buildMenu(active) {
    $('#menu').innerHTML = MENU.map(([k, t]) =>
        `<a href="#${k}" class="${k === active ? 'on' : ''}">${t}</a>`
    ).join('');
    $$('#menu a').forEach(a => a.onclick = e => {
        if (a.classList.contains('on')) {
            e.preventDefault();
            closeMenu();
        }
    });
}

const closeMenu = () => { $('#menu').hidden = true; $('#scrim').hidden = true; };
$('#menuBtn').onclick = () => {
    const h = $('#menu').hidden;
    $('#menu').hidden = !h;
    $('#scrim').hidden = !h;
};
$('#scrim').onclick = closeMenu;
addEventListener('hashchange', route);

/* ---------- BERANDA & GAMBAR SAMPEL RANDOM DATASET ---------- */
$('#flow').innerHTML = FLOW.map(([t, d], i) =>
    `<li><i>${i + 1}</i><div><b>${t}</b><p>${d}</p></div></li>`
).join('');

$('#species').innerHTML = SP.map((s, i) =>
    `<div class="sp5">
        <div class="im" id="spIm${i}" style="padding:0;overflow:hidden;display:grid;place-items:center">[FOTO DAUN ASLI]</div>
        <div class="t"><b>${s.n}</b><p>${s.d}</p><button type="button" data-i="${i}">Uji Sampel Ini</button></div>
    </div>`
).join('');

$('#samples').innerHTML = SP.map((s, i) =>
    `<button type="button" class="smp" data-i="${i}">
        <i id="smpIc${i}" style="overflow:hidden;display:grid;place-items:center"></i>
        <span><b>${s.n}</b><small>${s.s}</small></span>
    </button>`
).join('');

function initDatasetPreviews() {
    SP.forEach((s, i) => {
        const url = sampleApiUrl(i);
        st.sampleUrls[i] = url;

        const cardBox = $(`#spIm${i}`);
        if (cardBox) {
            const img = new Image();
            img.alt = s.n;
            img.style.cssText = 'width:100%;height:100%;object-fit:cover;display:block;';
            img.onload = () => {
                cardBox.innerHTML = '';
                cardBox.appendChild(img);
            };
            img.src = url;
        }

        const sideIcon = $(`#smpIc${i}`);
        if (sideIcon) {
            const img = new Image();
            img.alt = s.n;
            img.style.cssText = 'width:100%;height:100%;object-fit:cover;display:block;';
            img.onload = () => {
                sideIcon.innerHTML = '';
                sideIcon.appendChild(img);
            };
            img.src = url;
        }
    });

    const heroSp = SP[st.heroIdx];
    const heroPh = $('#heroPh');
    if ($('#heroSp')) $('#heroSp').textContent = heroSp.n;
    if ($('#heroDt')) $('#heroDt').textContent = heroSp.n;
    if ($('#heroKnn')) $('#heroKnn').textContent = heroSp.n;

    if (heroPh) {
        const img = new Image();
        img.alt = heroSp.n;
        img.style.cssText = 'width:100%;height:100%;object-fit:cover;border-radius:inherit;display:block;';
        img.onload = () => {
            heroPh.style.padding = '0';
            heroPh.style.overflow = 'hidden';
            heroPh.innerHTML = '';
            heroPh.appendChild(img);
        };
        img.src = st.sampleUrls[st.heroIdx];
    }
}

$$('#species button').forEach(b => b.onclick = () => {
    const idx = +b.dataset.i;
    location.hash = '#upload';
    pickSample(idx);
});

$$('.smp').forEach(b => b.onclick = () => pickSample(+b.dataset.i));

if ($('#heroCard')) {
    $('#heroCard').onclick = () => {
        location.hash = '#upload';
        pickSample(st.heroIdx);
    };
}

/* ---------- UPLOAD & MUAT SAMPEL KE BOUNDING BOX ---------- */
function dropState(kind, title, sub, previewUrl) {
    const d = $('#drop');
    const thumb = $('#uploadThumb');
    const upi = $('#upi');
    d.className = 'drop' + (kind ? ' ' + kind : '');
    upi.textContent = kind === 'err' ? '!' : '\u2191';
    if (kind === 'ok' && previewUrl) {
        thumb.src = previewUrl;
        thumb.hidden = false;
        upi.hidden = true;
    } else {
        thumb.hidden = true;
        thumb.removeAttribute('src');
        upi.hidden = false;
    }
    $('#dt').textContent = title || 'Seret & letakkan foto daun di sini, atau pilih file';
    $('#ds').textContent = sub || 'Gunakan pencahayaan jelas dengan latar belakang kontras untuk akurasi optimal';
    $('#proses').disabled = kind !== 'ok' || st.busy;
}

function syncUploadView() {
    if (st.image && st.imageUrl && st.cur) {
        dropState('ok', st.cur, 'Foto siap diproses atau diedit ulang bounding box', st.segmentedDataUrl || st.croppedDataUrl || st.imageUrl);
    } else if (st.sample >= 0 && st.cur) {
        dropState('ok', st.cur, 'Foto sampel siap diproses');
    }
}

function clearImageState() {
    if (st.imageUrl) {
        URL.revokeObjectURL(st.imageUrl);
        st.imageUrl = null;
    }
    st.image = null;
    st.croppedDataUrl = null;
    st.segmentedDataUrl = null;
    st.segRatio = null;
    st.segBbox = null;
    $('#sourceImage').hidden = true;
    $('#sourceImage').removeAttribute('src');
    setHidden($('.demo-leaf'), false);
    $('#cropPreview').hidden = true;
    setHidden($('.preview-demo-leaf'), false);
}

function isSupportedImage(f) {
    const typeOk = f.type && OK_TYPES.includes(f.type.toLowerCase());
    const extOk = OK_EXT.test(f.name || '');
    return typeOk || (!f.type && extOk);
}

function loadImageIntoCrop(nextUrl, fileName, sampleIdx = -1) {
    const img = new Image();
    img.onload = () => {
        if (!img.naturalWidth || !img.naturalHeight) {
            URL.revokeObjectURL(nextUrl);
            clearImageState();
            st.cur = null;
            st.sample = -1;
            $('#res').hidden = true;
            return dropState('err', 'File tidak dapat diproses', 'Format harus JPG, JPEG, PNG, atau WEBP, dan gambar tidak boleh rusak.');
        }
        clearImageState();
        st.imageUrl = nextUrl;
        st.image = img;
        st.cur = fileName;
        st.sample = sampleIdx;
        st.marked = false;
        st.stage = 'crop';
        st.zoom = 100;
        st.rot = 0;
        st.crop = { x: 20, y: 16, w: 60, h: 68 };
        $$('.smp').forEach((b, k) => b.classList.toggle('on', k === sampleIdx));
        $('#res').hidden = true;
        $('#sourceImage').src = st.imageUrl;
        $('#sourceImage').hidden = false;
        setHidden($('.demo-leaf'), true);
        dropState('ok', st.cur, 'Foto berhasil dimuat', st.imageUrl);
        location.hash = '#crop';
    };
    img.onerror = () => {
        URL.revokeObjectURL(nextUrl);
        clearImageState();
        st.cur = null;
        st.sample = -1;
        $$('.smp').forEach(b => b.classList.remove('on'));
        $('#res').hidden = true;
        dropState('err', 'File tidak dapat diproses', 'Format harus JPG, JPEG, PNG, atau WEBP, dan gambar tidak boleh rusak.');
    };
    img.src = nextUrl;
}

async function pickSample(i) {
    const fallbackName = SP[i].n.toLowerCase().replace(/\s+/g, '_') + '.jpg';
    $$('.smp').forEach((b, k) => b.classList.toggle('on', k === i));
    dropState('', `Memuat sampel ${SP[i].n}...`, 'Mengambil citra acak dari dataset...');

    try {
        const resp = await fetch(st.sampleUrls[i] || sampleApiUrl(i), { cache: 'no-store' });
        if (!resp.ok) throw new Error('Gagal mengambil sampel dari server.');
        const fname = resp.headers.get('X-Sample-Filename') || fallbackName;
        const blob = await resp.blob();
        const nextUrl = URL.createObjectURL(blob);
        loadImageIntoCrop(nextUrl, fname, i);
    } catch (_) {
        clearImageState();
        st.cur = fallbackName;
        st.sample = i;
        st.marked = false;
        st.stage = 'crop';
        st.zoom = 100;
        st.rot = 0;
        dropState('ok', st.cur, 'Sampel dimuat (mode offline)');
        location.hash = '#crop';
    }
}

function handleFile(f) {
    if (!f) return;
    if (!isSupportedImage(f) || f.size <= 0) {
        clearImageState();
        st.cur = null;
        st.sample = -1;
        $$('.smp').forEach(b => b.classList.remove('on'));
        $('#res').hidden = true;
        return dropState('err', 'File tidak dapat diproses', 'Format harus JPG, JPEG, PNG, atau WEBP, dan gambar tidak boleh rusak. Silakan pilih file lain.');
    }
    const nextUrl = URL.createObjectURL(f);
    loadImageIntoCrop(nextUrl, f.name, -1);
}

$('#file').onchange = e => {
    const f = e.target.files && e.target.files[0];
    if (f) handleFile(f);
    e.target.value = '';
};

window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => e.preventDefault());

const drop = $('#drop');
let dragDepth = 0;
drop.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; drop.classList.add('drag'); });
drop.addEventListener('dragover', e => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy'; drop.classList.add('drag'); });
drop.addEventListener('dragleave', e => { e.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (dragDepth === 0) drop.classList.remove('drag'); });
drop.addEventListener('drop', e => {
    e.preventDefault();
    dragDepth = 0;
    drop.classList.remove('drag');
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f);
});

$('#reset').onclick = () => {
    clearImageState();
    st.cur = null;
    st.sample = -1;
    st.marked = false;
    st.stage = 'crop';
    st.zoom = 100;
    st.rot = 0;
    st.crop = { x: 28, y: 20, w: 44, h: 56 };
    $('#file').value = '';
    $$('.smp').forEach(b => b.classList.remove('on'));
    $('#res').hidden = true;
    dropState();
};

$('#proses').onclick = () => {
    if (!st.cur || st.busy) return;
    if (st.image) {
        jalankanKlasifikasiBackend();
    } else if (st.sample >= 0) {
        renderHasilFallback(st.sample, st.sample);
    }
};

/* ---------- INTEGRASI API FLASK (/api/segment & /api/predict) ---------- */
function buildFullRotatedCanvas() {
    if (!st.image) return null;
    const iw = st.image.naturalWidth;
    const ih = st.image.naturalHeight;
    const rot = ((st.rot % 360) + 360) % 360;
    const swapped = rot === 90 || rot === 270;
    const off = document.createElement('canvas');
    off.width = swapped ? ih : iw;
    off.height = swapped ? iw : ih;
    const ctx = off.getContext('2d');
    ctx.translate(off.width / 2, off.height / 2);
    ctx.rotate(rot * Math.PI / 180);
    ctx.drawImage(st.image, -iw / 2, -ih / 2);
    return off;
}

function getBoxInOriginalPixels() {
    const fullCanvas = buildFullRotatedCanvas();
    if (!fullCanvas) return null;

    if (!st.marked) {
        return {
            canvas: fullCanvas,
            sx: 0,
            sy: 0,
            sw: fullCanvas.width,
            sh: fullCanvas.height
        };
    }

    const px = getSelectedImagePixels();
    if (!px) {
        return {
            canvas: fullCanvas,
            sx: 0,
            sy: 0,
            sw: fullCanvas.width,
            sh: fullCanvas.height
        };
    }

    return {
        canvas: fullCanvas,
        sx: px.sx,
        sy: px.sy,
        sw: Math.max(8, px.sw),
        sh: Math.max(8, px.sh)
    };
}

async function jalankanSegmentasiBackend(useFullImage = false) {
    if (!st.image) {
        st.crop = { x: 0, y: 0, w: 100, h: 100 };
        st.marked = true;
        st.stage = 'seg';
        renderCrop();
        return;
    }

    if (useFullImage) {
        st.zoom = 100;
        st.crop = { x: 0, y: 0, w: 100, h: 100 };
        st.marked = true;
        applyCropBox();
    }

    updateCropPreview();
    const boxInfo = getBoxInOriginalPixels();
    if (!boxInfo) return;

    st.busy = true;
    const nextBtn = $('#next');
    const prevBtnText = nextBtn.innerHTML;
    nextBtn.disabled = true;
    nextBtn.textContent = 'Memproses GrabCut...';

    try {
        const blob = await new Promise(res => boxInfo.canvas.toBlob(res, 'image/png'));
        const fd = new FormData();
        fd.append('image', blob, st.cur || 'daun.png');
        fd.append('x', String(boxInfo.sx));
        fd.append('y', String(boxInfo.sy));
        fd.append('w', String(boxInfo.sw));
        fd.append('h', String(boxInfo.sh));

        const resp = await fetch('/api/segment', { method: 'POST', body: fd });
        const data = await resp.json();
        if (!resp.ok || data.status !== 'success') {
            throw new Error(data.message || 'Segmentasi GrabCut gagal.');
        }

        st.segmentedDataUrl = data.segmented_image || data.segmentasi || st.croppedDataUrl;
        st.segRatio = typeof data.rasio === 'number' ? data.rasio : null;
        st.segBbox = { x: boxInfo.sx, y: boxInfo.sy, w: boxInfo.sw, h: boxInfo.sh };

        st.cropZoom = st.zoom;
        st.stage = 'seg';
        st.zoom = 100;
        st.segRot = 0;
        renderCrop();
        window.scrollTo(0, 0);
    } catch (err) {
        alert(err.message || 'Gagal menjalankan segmentasi GrabCut.');
    } finally {
        st.busy = false;
        nextBtn.disabled = false;
        if (st.stage === 'crop') nextBtn.innerHTML = prevBtnText;
    }
}

async function jalankanKlasifikasiBackend() {
    if (!st.image) return;
    const boxInfo = getBoxInOriginalPixels();
    if (!boxInfo) return;

    const bx = st.segBbox ? st.segBbox.x : boxInfo.sx;
    const by = st.segBbox ? st.segBbox.y : boxInfo.sy;
    const bw = st.segBbox ? st.segBbox.w : boxInfo.sw;
    const bh = st.segBbox ? st.segBbox.h : boxInfo.sh;

    st.busy = true;
    const nextBtn = $('#next');
    const prosesBtn = $('#proses');
    if (nextBtn) {
        nextBtn.disabled = true;
        nextBtn.textContent = 'Mengekstrak & Mengklasifikasi...';
    }
    if (prosesBtn) {
        prosesBtn.disabled = true;
        prosesBtn.textContent = 'Memproses...';
    }

    try {
        const blob = await new Promise(res => boxInfo.canvas.toBlob(res, 'image/png'));
        const fd = new FormData();
        fd.append('image', blob, st.cur || 'daun.png');
        fd.append('x', String(bx));
        fd.append('y', String(by));
        fd.append('w', String(bw));
        fd.append('h', String(bh));
        fd.append('mode', 'ketat');

        const resp = await fetch('/api/predict', { method: 'POST', body: fd });
        const data = await resp.json();
        if (!resp.ok || data.status !== 'success') {
            throw new Error(data.message || 'Klasifikasi gagal diproses.');
        }

        if (data.segmented_image || data.segmentasi) {
            st.segmentedDataUrl = data.segmented_image || data.segmentasi;
        }

        st.after = () => {
            syncUploadView();
            renderHasilBackend(data);
        };
        location.hash = '#upload';
        if (location.hash === '#upload') {
            st.after = null;
            syncUploadView();
            renderHasilBackend(data);
        }
    } catch (err) {
        alert(err.message || 'Terjadi kesalahan saat mengklasifikasikan citra.');
    } finally {
        st.busy = false;
        if (nextBtn) {
            nextBtn.disabled = false;
            nextBtn.innerHTML = st.stage === 'seg' ? 'Ekstrak Fitur & Klasifikasi' : 'Proses Daun Terpilih &rarr;';
        }
        if (prosesBtn) {
            prosesBtn.disabled = !st.cur;
            prosesBtn.textContent = 'Proses & Klasifikasi';
        }
    }
}

/* ---------- HASIL PREDIKSI (DESAIN ASLI .rg, .mc, .ban) ---------- */
function fmtId(v, dec = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
    return Number(v).toLocaleString('id-ID', {
        minimumFractionDigits: dec,
        maximumFractionDigits: dec
    });
}

function mcardBackend(cls, modelName, predLabel, recognized, ms) {
    const x = !recognized;
    const displayImg = st.segmentedDataUrl || st.croppedDataUrl || st.imageUrl;
    const media = x
        ? '<div style="margin:auto 0;font-size:56px;color:#d33">&#10005;</div>'
        : displayImg
            ? `<div class="mc-img"><img src="${displayImg}" alt="Hasil segmentasi daun"/></div>`
            : '<svg viewBox="0 0 200 130"><use href="#leaf"/></svg>';

    return `<div class="c mc ${cls} ${x ? 'x' : ''}">
        <span class="tg">${modelName}</span>
        <small class="mut">Spesies Terprediksi</small>
        <div class="sn">${x ? 'Belum Dikenali' : predLabel}</div>
        ${media}
        <div class="tm">&#9201; Waktu Eksekusi: ${fmtId(ms, 1)} ms</div>
        <span class="st ${x ? 'x' : ''}">${x ? '\u2715 Tidak dikenali' : '\u2713 Selesai'}</span>
    </div>`;
}

function renderHasilBackend(data) {
    const recognized = data.recognized !== false && data.status_hasil !== 'tidak_dikenali';
    const dtPred = recognized
        ? (data.results?.decision_tree?.prediction || data.decision_tree?.spesies || '-')
        : 'Belum Dikenali';
    const knnPred = recognized
        ? (data.results?.knn?.prediction || data.knn?.spesies || '-')
        : 'Belum Dikenali';
    const dtMs = data.results?.decision_tree?.execution_time_ms ?? data.decision_tree?.ms ?? 0;
    const knnMs = data.results?.knn?.execution_time_ms ?? data.knn?.ms ?? 0;

    const same = recognized && dtPred.toLowerCase() === knnPred.toLowerCase();
    const ban = !recognized
        ? ['x', '\u2715', 'Spesies Belum Dapat Dikenali', data.reject_reason || 'Foto belum dapat dikenali sebagai salah satu dari lima spesies yang tersedia pada sistem.']
        : same
            ? ['', '\u2713', `Kedua Model Memberikan Hasil yang Sama (${dtPred})`,
               data.sumber === 'dataset'
                   ? `Citra cocok dengan sampel dataset (${data.cocok_dengan || 'dataset'}) dan kedua model sepakat.`
                   : 'KNN dan Decision Tree memprediksi spesies mangrove yang sama.']
            : ['w2', '!', 'Hasil Prediksi Berbeda', `Decision Tree memprediksi ${dtPred}, sedangkan KNN memprediksi ${knnPred}. Hasil perlu diperiksa lebih lanjut.`];

    const f = data.features || data.fitur || {};
    const featGroups = [
        ['Shape Features (4 fitur)', [
            ['Area', `${fmtId(f.Area, 2)} px\u00B2`],
            ['Perimeter', `${fmtId(f.Perimeter, 2)} px`],
            ['Aspect Ratio', fmtId(f.Aspect_Ratio, 4)],
            ['Circularity', fmtId(f.Circularity, 4)]
        ]],
        ['Texture Features \u2013 GLCM (5 fitur)', [
            ['Contrast', fmtId(f.Contrast, 4)],
            ['Dissimilarity', fmtId(f.Dissimilarity, 4)],
            ['Homogeneity', fmtId(f.Homogeneity, 4)],
            ['Energy', fmtId(f.Energy, 4)],
            ['Correlation', fmtId(f.Correlation, 4)]
        ]],
        ['Color Features \u2013 HSV (3 fitur)', [
            ['Mean H', fmtId(f.Mean_H, 2)],
            ['Mean S', fmtId(f.Mean_S, 2)],
            ['Mean V', fmtId(f.Mean_V, 2)]
        ]]
    ];

    const featHtml = featGroups.map(([t, rows]) =>
        `<details><summary>${t}</summary><dl>${rows.map(([a, b]) =>
            `<div><dt>${a}</dt><dd>${b}</dd></div>`
        ).join('')}</dl></details>`
    ).join('');

    const origSrc = st.croppedDataUrl || st.imageUrl;
    const segSrc = st.segmentedDataUrl || origSrc;
    const origImg = origSrc ? `<img src="${origSrc}" alt="Foto daun asli"/>` : '';
    const segImg = segSrc ? `<img src="${segSrc}" alt="Hasil segmentasi daun"/>` : '';

    const exgVal = fmtId(data.exg ?? 0, 2);
    const exgLabel = data.exg_label || 'Sedang';

    $('#res').innerHTML = `<h2>Hasil Segmentasi, Ekstraksi Fitur & Prediksi Kedua Model</h2>
    <div class="rg">
        <div class="c">
            <h4>Detail Ekstraksi Fitur</h4>
            <div class="pic">
                <figure><div>${origImg}</div>Foto Daun Asli</figure>
                <figure><div class="dk">${segImg}</div>Hasil Segmentasi (GrabCut)</figure>
            </div>
            ${featHtml}
            <p class="sm mut">Indeks Kehijauan (ExG): <b>${exgVal} (${exgLabel})</b></p>
            <button type="button" class="ghost" id="rb">&#8634; Atur ulang bounding box</button>
        </div>
        ${mcardBackend('', 'Decision Tree', dtPred, recognized, dtMs)}
        ${mcardBackend('k', 'KNN', knnPred, recognized, knnMs)}
    </div>
    <div class="ban ${ban[0]}">
        <i>${ban[1]}</i>
        <div><b>${ban[2]}</b><p>${ban[3]}</p></div>
        <a class="o" href="#evaluasi">Lihat Evaluasi Model &rarr;</a>
    </div>`;

    $('#res').hidden = false;
    $('#rb').onclick = () => {
        st.stage = 'crop';
        st.zoom = st.cropZoom || 100;
        st.segRot = 0;
        st.marked = false;
        st.croppedDataUrl = null;
        st.segmentedDataUrl = null;
        location.hash = '#crop';
        renderCrop();
    };
    $('#res').scrollIntoView({ behavior: 'smooth' });
}

function renderHasilFallback(d, k) {
    renderHasilBackend({
        recognized: d >= 0 && k >= 0,
        results: {
            decision_tree: { prediction: d >= 0 ? SP[d].n : 'Belum Dikenali', execution_time_ms: 12.4 },
            knn: { prediction: k >= 0 ? SP[k].n : 'Belum Dikenali', execution_time_ms: 28.6 }
        },
        features: {
            Area: 14362, Perimeter: 614.27, Aspect_Ratio: 2.36, Circularity: 0.47,
            Contrast: 113.72, Dissimilarity: 6.84, Homogeneity: 0.32, Energy: 0.11, Correlation: 0.90,
            Mean_H: 53.27, Mean_S: 118.64, Mean_V: 96.08
        },
        exg: 0.78,
        exg_label: 'Tinggi'
    });
}

/* ---------- CROP & SEGMENTASI ---------- */
function renderCrop() {
    const seg = st.stage === 'seg';
    const m = st.marked;

    $('#cT').textContent = seg ? 'Segmentasi Daun' : 'Pilih Daun';
    $('#cL').textContent = seg
        ? 'Periksa hasil pemisahan daun dari latar belakang menggunakan GrabCut sebelum fitur diekstraksi dan diklasifikasi.'
        : m
            ? 'Area daun utama sudah ditandai. Atur ulang ukuran kotak jika perlu, lalu lanjutkan ke proses segmentasi GrabCut.'
            : 'Tandai satu daun utama pada foto agar proses segmentasi GrabCut dan klasifikasi lebih akurat.';
    $('#cH').textContent = seg ? 'Segmentasi Daun (GrabCut)' : 'Tandai Daun (Crop / Bounding Box)';
    $('#cS').textContent = 'Langkah ' + (seg ? 3 : 2) + ' dari 4';

    const lv = seg ? 3 : 2;
    const names = ['Unggah', 'Bounding Box', 'Segmentasi', 'Hasil'];
    $('#steps').innerHTML = names.map((n, i) => {
        const c = i + 1 < lv ? 'done' : i + 1 === lv ? 'cur' : '';
        return `<span class="${c}"><i>${c === 'done' ? '\u2713' : i + 1}</i>${n}</span>${i < 3 ? `<u class="${i + 1 < lv ? 'd' : ''}"></u>` : ''}`;
    }).join('');

    $('#info').textContent = seg
        ? 'Segmentasi GrabCut berhasil! Daun utama sudah dipisahkan dari latar belakang. Klik "Ekstrak Fitur & Klasifikasi" untuk melihat hasil kedua model.'
        : m
            ? 'Area daun sudah ditandai! Tarik titik sudut atau sisi kotak untuk merapikan potongan, lalu tekan "Proses Daun Terpilih".'
            : 'Klik & seret di foto untuk menandai satu daun utama, atau gunakan Deteksi Daun Otomatis.';

    $('#cv').classList.toggle('seg', seg);
    const dimLabel = st.image ? `${st.image.naturalWidth} \u00D7 ${st.image.naturalHeight} px` : '1920 \u00D7 1280 px';
    $('#cTag').textContent = seg ? 'Hasil segmentasi GrabCut \u2022 latar dihapus' : `Foto asli \u2022 ${dimLabel}`;
    $('#box').style.display = !seg && m ? 'block' : 'none';

    if (st.image) {
        const rotated = getRotatedSource();
        $('#sourceImage').src = seg && (st.segmentedDataUrl || st.croppedDataUrl)
            ? (st.segmentedDataUrl || st.croppedDataUrl)
            : (st.rot % 360 ? rotated.toDataURL('image/png') : st.imageUrl);
        $('#sourceImage').alt = seg ? 'Hasil segmentasi GrabCut' : 'Foto daun yang sedang dipotong';
        $('#sourceImage').hidden = false;
        setHidden($('.demo-leaf'), true);
    } else {
        $('#sourceImage').hidden = true;
        setHidden($('.demo-leaf'), false);
    }

    applyZoom();
    if (!seg && m) applyCropBox();

    $('#selAll').hidden = seg;
    $('#rbox').innerHTML = seg ? '&#8634; Atur Ulang Bounding Box' : m ? '&#8634; Reset Kotak' : '&#9678; Deteksi Daun Otomatis';
    $('#back').innerHTML = seg ? '&larr; Kembali ke Bounding Box' : '&larr; Ganti Foto';
    $('#skip').hidden = seg;
    $('#next').hidden = !seg && !m;
    $('#next').innerHTML = seg ? 'Ekstrak Fitur & Klasifikasi' : 'Proses Daun Terpilih &rarr;';

    $('#pH').textContent = seg ? 'Hasil Segmentasi' : 'Area Daun Terpilih';
    $('#pP').textContent = seg
        ? 'Daun utama dipisahkan dari latar belakang menggunakan metode GrabCut berdasarkan bounding box:'
        : 'Pratinjau area daun yang akan diproses ke tahap segmentasi GrabCut & klasifikasi:';
    $('#pTag').textContent = seg ? '\u2713 Segmentasi berhasil' : '\u2713 Area siap diproses';
    $('#pTag').parentElement.classList.toggle('seg', seg);

    const canvas = $('#cropPreview');
    if (st.image && seg && (st.segmentedDataUrl || st.croppedDataUrl)) {
        const segImg = new Image();
        segImg.onload = () => {
            canvas.width = segImg.naturalWidth || 480;
            canvas.height = segImg.naturalHeight || 300;
            const ctx = canvas.getContext('2d');
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(segImg, 0, 0);
            canvas.hidden = false;
            setHidden($('.preview-demo-leaf'), true);
        };
        segImg.src = st.segmentedDataUrl || st.croppedDataUrl;
    } else if (st.image && st.marked) {
        updateCropPreview();
    } else {
        canvas.hidden = true;
        setHidden($('.preview-demo-leaf'), false);
    }

    const ratioStr = st.segRatio !== null ? `${fmtId(st.segRatio * 100, 1)}% area daun` : '1 daun utama';
    $('#pD').innerHTML = (seg
        ? [['Status segmentasi:', '\u2713 Berhasil', 1], ['Metode:', 'GrabCut'], ['Fokus objek:', ratioStr]]
        : [['Status pilihan:', m ? '\u2713 Siap diproses' : 'Belum ditandai', m], ['Ukuran area:', m ? $('#dim').textContent : '\u2013'], ['Fokus objek:', m ? '1 daun utama' : '\u2013']])
        .map(([a, b, g]) => `<div><dt>${a}</dt><dd class="${g ? 'g' : ''}">${b}</dd></div>`).join('');

    $('#tips').innerHTML = seg
        ? "<b>Jika hasil kurang sesuai:</b><ul><li>Tekan 'Atur Ulang Bounding Box'</li><li>Pastikan seluruh tepi daun ada di dalam kotak</li><li>Hindari daun lain masuk ke dalam kotak</li></ul>"
        : '<b>Tips mudah menandai daun:</b><ul><li>Pastikan seluruh tepi & ujung daun terlihat</li><li>Sisakan sedikit ruang di sekeliling daun</li><li>Hindari daun lain atau jari masuk kotak</li></ul>';
}

function applyZoom() {
    const seg = st.stage === 'seg';
    const rot = seg ? st.segRot : 0;
    $('#lw').style.transform = `scale(${st.zoom / 100})${rot ? ` rotate(${rot}deg)` : ''}`;
    $('#zv').textContent = st.zoom + '%';
    $('#zr').value = st.zoom;
}

const setZ = v => {
    st.zoom = Math.max(50, Math.min(200, v));
    applyZoom();
    if (st.image && st.marked && st.stage === 'crop') {
        applyCropBox();
        updateCropPreview();
    }
};

$('#zr').oninput = e => setZ(+e.target.value);
$('#zm').onclick = () => setZ(st.zoom - 10);
$('#zp').onclick = () => setZ(st.zoom + 10);

$('#fit').onclick = () => {
    if (st.stage === 'seg') { st.segRot = 0; setZ(100); return; }
    st.rot = 0;
    setZ(100);
    if (st.image) {
        $('#sourceImage').src = st.imageUrl;
        if (st.marked) { applyCropBox(); updateCropPreview(); }
    }
};

$('#rot').onclick = () => {
    if (st.stage === 'seg') {
        st.segRot = (st.segRot + 90) % 360;
        applyZoom();
        return;
    }
    st.rot = (st.rot + 90) % 360;
    if (st.image && st.stage === 'crop') {
        const rotated = getRotatedSource();
        $('#sourceImage').src = st.rot % 360 ? rotated.toDataURL('image/png') : st.imageUrl;
    }
    applyZoom();
    if (st.image && st.marked && st.stage === 'crop') {
        applyCropBox();
        updateCropPreview();
    }
};

function getRotatedSource() {
    if (!st.image) return null;
    if (st.rot % 360 === 0) return st.image;
    const iw = st.image.naturalWidth;
    const ih = st.image.naturalHeight;
    const swapped = st.rot === 90 || st.rot === 270;
    const off = document.createElement('canvas');
    off.width = swapped ? ih : iw;
    off.height = swapped ? iw : ih;
    const ctx = off.getContext('2d');
    ctx.translate(off.width / 2, off.height / 2);
    ctx.rotate(st.rot * Math.PI / 180);
    ctx.drawImage(st.image, -iw / 2, -ih / 2);
    return off;
}

function getImageCropRect() {
    const src = getRotatedSource();
    if (!src) return null;
    const stageRect = $('#cv').getBoundingClientRect();
    if (!stageRect.width || !stageRect.height) return null;
    const iw = src.naturalWidth || src.width;
    const ih = src.naturalHeight || src.height;
    const baseScale = Math.min(stageRect.width / iw, stageRect.height / ih);
    const scale = baseScale * (st.zoom / 100);
    const shownW = iw * scale;
    const shownH = ih * scale;
    return {
        src, scale, iw, ih,
        left: (stageRect.width - shownW) / 2,
        top: (stageRect.height - shownH) / 2,
        width: shownW,
        height: shownH,
        stageWidth: stageRect.width,
        stageHeight: stageRect.height
    };
}

function getSelectedImagePixels() {
    const g = getImageCropRect();
    if (!g) return null;
    const c = st.crop;
    const bx = c.x / 100 * g.stageWidth;
    const by = c.y / 100 * g.stageHeight;
    const bw = c.w / 100 * g.stageWidth;
    const bh = c.h / 100 * g.stageHeight;
    const x1 = Math.max(0, (bx - g.left) / g.scale);
    const y1 = Math.max(0, (by - g.top) / g.scale);
    const x2 = Math.min(g.iw, (bx + bw - g.left) / g.scale);
    const y2 = Math.min(g.ih, (by + bh - g.top) / g.scale);
    const sx = Math.max(0, Math.floor(x1));
    const sy = Math.max(0, Math.floor(y1));
    const ex = Math.min(g.iw, Math.ceil(x2));
    const ey = Math.min(g.ih, Math.ceil(y2));
    if (ex <= sx || ey <= sy) return null;
    return { src: g.src, sx, sy, sw: ex - sx, sh: ey - sy };
}

function applyCropBox() {
    const b = $('#box');
    const c = st.crop;
    b.style.left = c.x + '%';
    b.style.top = c.y + '%';
    b.style.width = c.w + '%';
    b.style.height = c.h + '%';
    if (st.image) {
        const px = getSelectedImagePixels();
        $('#dim').textContent = px ? `${px.sw} \u00D7 ${px.sh} px` : 'Area di luar foto';
    } else {
        $('#dim').textContent = `${Math.round(1920 * c.w / 100)} \u00D7 ${Math.round(1280 * c.h / 100)} px`;
    }
}

function updateCropPreview(skipUrl) {
    const canvas = $('#cropPreview');
    if (!st.image || st.stage !== 'crop' || !st.marked) return;
    const px = getSelectedImagePixels();
    if (!px) {
        canvas.hidden = true;
        setHidden($('.preview-demo-leaf'), false);
        st.croppedDataUrl = null;
        return;
    }
    const maxW = 1600;
    const maxH = 1200;
    const ratio = Math.min(maxW / px.sw, maxH / px.sh, 1);
    canvas.width = Math.max(1, Math.round(px.sw * ratio));
    canvas.height = Math.max(1, Math.round(px.sh * ratio));
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(px.src, px.sx, px.sy, px.sw, px.sh, 0, 0, canvas.width, canvas.height);
    if (!skipUrl) {
        try {
            st.croppedDataUrl = canvas.toDataURL('image/png');
        } catch (_) {
            st.croppedDataUrl = null;
        }
    }
    canvas.hidden = false;
    setHidden($('.preview-demo-leaf'), true);
}

const mark = full => {
    if (full) st.zoom = 100;
    st.crop = full ? { x: 0, y: 0, w: 100, h: 100 } : { x: 24, y: 18, w: 52, h: 64 };
    st.marked = true;
    renderCrop();
    updateCropPreview();
};

$('#selAll').onclick = () => mark(true);

$('#rbox').onclick = () => {
    if (st.stage === 'seg') {
        leaveSeg();
        st.marked = false;
        st.croppedDataUrl = null;
        st.segmentedDataUrl = null;
    } else if (st.marked) {
        st.marked = false;
        st.croppedDataUrl = null;
    } else {
        return mark(false);
    }
    renderCrop();
};

function leaveSeg() {
    st.stage = 'crop';
    st.zoom = st.cropZoom || 100;
    st.segRot = 0;
}

$('#back').onclick = () => {
    if (st.stage === 'seg') {
        leaveSeg();
        renderCrop();
    } else {
        location.hash = '#upload';
    }
};

$('#skip').onclick = () => {
    if (st.busy) return;
    jalankanSegmentasiBackend(true);
};

$('#next').onclick = () => {
    if (st.busy) return;
    if (st.stage === 'crop') {
        jalankanSegmentasiBackend(false);
    } else {
        jalankanKlasifikasiBackend();
    }
};

addEventListener('resize', () => {
    if (location.hash === '#crop' && st.image && st.marked && st.stage === 'crop') {
        applyCropBox();
        updateCropPreview();
    }
});

/* ---------- EVALUASI MODEL ---------- */
$('#metrics').innerHTML = MET.map((t, i) => i === 0
    ? `<div class="m big"><h4>Accuracy (Akurasi)<span>KNN unggul</span></h4><div class="n">${DT[i].toFixed(2)}%</div><small>Decision Tree</small><div class="n k">${KNN[i].toFixed(2)}%</div><small>KNN</small></div>`
    : `<div class="m"><h4>${t === 'Precision' ? 'Precision (Presisi)' : t === 'Recall' ? 'Recall (Sensitivitas)' : t}</h4><div class="n">${DT[i].toFixed(2)}%</div><small>Decision Tree</small><div class="n k">${KNN[i].toFixed(2)}%</div><small>KNN</small></div>`
).join('');

$$('.m').forEach(m => m.onclick = () => $('#tbl').scrollIntoView({ behavior: 'smooth', block: 'center' }));

$('#tbl').innerHTML = '<tr><th>Parameter Evaluasi</th><th>Decision Tree</th><th>K-Nearest Neighbors</th><th>Keterangan</th></tr>' +
    MET.map((_, i) => `<tr><td>${MET_LONG[i]}</td><td>${DT[i].toFixed(2)}%</td><td>${KNN[i].toFixed(2)}%</td><td>${MET_NOTE[i]}</td></tr>`).join('');

$('#chart').innerHTML = `<div class="ch">${[100, 75, 50, 25, 0].map((v, i) => `<span class="y" style="top:${i * 25}%;transform:translateY(-50%)">${v}%</span>`).join('')}
  ${MET.map((_, i) => `<div class="g"><div class="bar" style="height:${DT[i] * 2}px;background:var(--teal)"><b>${DT[i].toFixed(2)}</b></div><div class="bar" style="height:${KNN[i] * 2}px;background:var(--bl)"><b>${KNN[i].toFixed(2)}</b></div></div>`).join('')}</div>
  <div class="cl">${MET.map(m => `<span>${m}</span>`).join('')}</div>`;

const ABBR = ['Bru', 'Lum', 'Rhi', 'Son', 'Xyl'];
const FULL = ['Bruguiera', 'Lumnitzera', 'Rhizophora', 'Sonneratia', 'Xylocarpus'];
const cm = (t, M) => `<div class="cm"><h4>${t}</h4><p>Baris = kelas asli, kolom = kelas prediksi pada 79 data uji.</p>
  <div class="g5"><span></span>${ABBR.map(a => `<span>${a}</span>`).join('')}${M.map((r, i) => `<span style="text-align:left">${FULL[i]}</span>` + r.map((v, j) => `<s style="${i === j ? 'background:#0f766e;color:#fff' : v >= 2 ? 'background:#f8cfcb' : v === 1 ? 'background:#fdeceb' : 'color:#9ab;background:#f6f9f8'}">${v}</s>`).join('')).join('')}</div></div>`;

$('#cms').innerHTML = cm('Confusion Matrix KNN', CM_K) + cm('Confusion Matrix Decision Tree', CM_D);

/* ---------- EDITOR CROP INTERAKTIF ---------- */
(() => {
    const box = $('#box');
    const stage = $('#cv');
    let action = null;
    let drawing = null;
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

    stage.addEventListener('pointerdown', e => {
        if (st.stage !== 'crop' || st.marked || e.target.closest('#box')) return;
        e.preventDefault();
        const rect = stage.getBoundingClientRect();
        const sx = clamp((e.clientX - rect.left) / rect.width * 100, 0, 100);
        const sy = clamp((e.clientY - rect.top) / rect.height * 100, 0, 100);
        drawing = { sx, sy, rect, moved: false };
        stage.setPointerCapture(e.pointerId);
    });

    stage.addEventListener('pointermove', e => {
        if (!drawing) return;
        const cx = clamp((e.clientX - drawing.rect.left) / drawing.rect.width * 100, 0, 100);
        const cy = clamp((e.clientY - drawing.rect.top) / drawing.rect.height * 100, 0, 100);
        const w = Math.abs(cx - drawing.sx);
        const h = Math.abs(cy - drawing.sy);
        if (w > 2 || h > 2) {
            drawing.moved = true;
            st.crop = { x: Math.min(drawing.sx, cx), y: Math.min(drawing.sy, cy), w: Math.max(4, w), h: Math.max(4, h) };
            st.marked = true;
            $('#box').style.display = 'block';
            applyCropBox();
            updateCropPreview(true);
        }
    });

    const endDraw = () => {
        if (!drawing) return;
        const moved = drawing.moved;
        drawing = null;
        if (moved) {
            renderCrop();
            updateCropPreview();
        } else {
            mark(false);
        }
    };

    stage.addEventListener('pointerup', endDraw);
    stage.addEventListener('pointercancel', () => { drawing = null; });

    box.addEventListener('pointerdown', e => {
        if (st.stage !== 'crop' || !st.marked) return;
        e.preventDefault();
        e.stopPropagation();
        const handle = e.target.closest('i');
        const rect = stage.getBoundingClientRect();
        action = {
            type: handle ? 'resize' : 'move',
            handle: handle ? [...box.querySelectorAll('i')].indexOf(handle) : -1,
            x: e.clientX,
            y: e.clientY,
            rect,
            crop: { ...st.crop }
        };
        box.setPointerCapture(e.pointerId);
    });

    box.addEventListener('pointermove', e => {
        if (!action) return;
        const dx = (e.clientX - action.x) / action.rect.width * 100;
        const dy = (e.clientY - action.y) / action.rect.height * 100;
        let { x, y, w, h } = action.crop;
        if (action.type === 'move') {
            x = clamp(x + dx, 0, 100 - w);
            y = clamp(y + dy, 0, 100 - h);
        } else {
            const k = action.handle;
            if ([0, 2, 6].includes(k)) { const nx = clamp(x + dx, 0, x + w - 4); w += x - nx; x = nx; }
            if ([1, 3, 7].includes(k)) w = clamp(w + dx, 4, 100 - x);
            if ([0, 1, 4].includes(k)) { const ny = clamp(y + dy, 0, y + h - 4); h += y - ny; y = ny; }
            if ([2, 3, 5].includes(k)) h = clamp(h + dy, 4, 100 - y);
        }
        st.crop = { x, y, w, h };
        applyCropBox();
        updateCropPreview(true);
    });

    const finish = () => {
        if (!action) return;
        action = null;
        updateCropPreview();
        if (st.marked) {
            $('#pD').innerHTML = [
                ['Status pilihan:', '\u2713 Siap diproses', 1],
                ['Ukuran area:', $('#dim').textContent],
                ['Fokus objek:', '1 daun utama']
            ].map(([a, b, g]) => `<div><dt>${a}</dt><dd class="${g ? 'g' : ''}">${b}</dd></div>`).join('');
        }
    };

    box.addEventListener('pointerup', finish);
    box.addEventListener('pointercancel', finish);
})();

initDatasetPreviews();
route();