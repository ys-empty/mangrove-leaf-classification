/* MangroveAI - UI saja (tanpa model ML). Alur mengikuti prototype Figma. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
// Elemen SVG tidak punya properti .hidden, jadi atribut diatur langsung agar benar-benar tersembunyi.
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
const MENU = [['beranda', 'Beranda'], ['upload', 'Upload & Prediksi'], ['evaluasi', 'Evaluasi Model'], ['tentang', 'Tentang']];
const DT = [62.03, 61.45, 62.03, 61.20], KNN = [74.68, 77.65, 74.68, 75.37];
const MET = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
const MET_LONG = ['Accuracy (Akurasi Keseluruhan)', 'Precision (Makro Rata-rata)', 'Recall (Sensitivitas Rata-rata)', 'F1-Score (Harmonic Mean)'];
const MET_NOTE = ['KNN unggul 12.65% pada data uji (79 citra).', 'Tingkat ketepatan prediksi positif per kelas spesies.', 'Kemampuan model mengenali kembali seluruh sampel kelas.', 'Keseimbangan antara presisi dan sensitivitas.'];
const CM_K = [[13, 1, 1, 0, 1], [1, 11, 0, 2, 1], [1, 1, 14, 1, 1], [0, 1, 2, 11, 1], [1, 2, 1, 1, 10]];
const CM_D = [[10, 2, 2, 1, 1], [2, 9, 1, 2, 1], [2, 2, 11, 1, 2], [1, 2, 2, 9, 1], [1, 1, 1, 2, 10]];
const FEAT = [
    ['Shape Features (4 fitur)', [['Area', '14.362,00 px\u00B2'], ['Perimeter', '614,27 px'], ['Aspect Ratio', '2,36'], ['Circularity', '0,47']]],
    ['Texture Features \u2013 GLCM (5 fitur)', [['Contrast', '113,72'], ['Dissimilarity', '6,84'], ['Homogeneity', '0,32'], ['Energy', '0,11'], ['Correlation', '0,90']]],
    ['Color Features \u2013 HSV (3 fitur)', [['Mean H', '53,27'], ['Mean S', '118,64'], ['Mean V', '96,08']]]
];
const OK_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
const OK_EXT = /\.(jpe?g|png|webp)$/i;
/* ---------- STATE ---------- */
/* Menyimpan gambar aktif, tahap proses, posisi crop, zoom, dan rotasi. */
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
    cropZoom: 100,
    segRot: 0,
    crop: { x: 28, y: 20, w: 44, h: 56 }
};
/* ---------- NAVIGASI & MENU ---------- */
/* Mengatur perpindahan halaman berdasarkan hash URL dan menu navigasi. */
function route() {
    let v = location.hash.slice(1) || 'beranda';
    if (!$(`.view[data-v="${v}"]`))
        v = 'beranda';
    if (v === 'crop' && !st.cur) {
        location.hash = '#upload';
        return;
    }
    $$('.view').forEach(e => e.classList.toggle('on', e.dataset.v === v));
    if (v === 'crop')
        renderCrop();
    else if (v === 'upload')
        syncUploadView();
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
    $('#menu').innerHTML = MENU.map(([k, t]) => `<a href="#${k}" class="${k === active ? 'on' : ''}">${t}</a>`).join('');
    $$('#menu a').forEach(a => a.onclick = e => { if (a.classList.contains('on')) {
        e.preventDefault();
        closeMenu();
    } });
}
const closeMenu = () => { $('#menu').hidden = true; $('#scrim').hidden = true; };
$('#menuBtn').onclick = () => { const h = $('#menu').hidden; $('#menu').hidden = !h; $('#scrim').hidden = !h; };
$('#scrim').onclick = closeMenu;
addEventListener('hashchange', route);
/* ---------- BERANDA ---------- */
/* Menyiapkan konten beranda seperti alur kerja dan daftar spesies. */
$('#flow').innerHTML = FLOW.map(([t, d], i) => `<li><i>${i + 1}</i><div><b>${t}</b><p>${d}</p></div></li>`).join('');
$('#species').innerHTML = SP.map((s, i) => `<div class="sp5"><div class="im">[FOTO DAUN ASLI]</div><div class="t"><b>${s.n}</b><p>${s.d}</p><button type="button" data-i="${i}">Uji Sampel Ini</button></div></div>`).join('');
$$('#species button').forEach(b => b.onclick = () => { st.after = () => pickSample(+b.dataset.i); location.hash = '#upload'; });
/* ---------- UPLOAD GAMBAR ---------- */
/* Memvalidasi file, memuat gambar sampel, dan mengelola pratinjau upload. */
$('#samples').innerHTML = SP.map((s, i) => `<button type="button" class="smp" data-i="${i}"><i></i><span><b>${s.n}</b><small>${s.s}</small></span></button>`).join('');
$$('.smp').forEach(b => b.onclick = () => pickSample(+b.dataset.i));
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
    $('#proses').disabled = kind !== 'ok';
}
function syncUploadView() {
    if (st.image && st.imageUrl && st.cur) {
        dropState('ok', st.cur, 'Foto berhasil diunggah', st.croppedDataUrl || st.imageUrl);
    } else if (st.sample >= 0 && st.cur) {
        dropState('ok', st.cur, 'Foto berhasil diunggah');
    }
}
function clearImageState() {
    if (st.imageUrl) {
        URL.revokeObjectURL(st.imageUrl);
        st.imageUrl = null;
    }
    st.image = null;
    st.croppedDataUrl = null;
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
function pickSample(i) {
    clearImageState();
    st.cur = SP[i].n.toLowerCase().replace(/\s+/g, '_') + '.jpg';
    st.sample = i;
    st.marked = false;
    st.stage = 'crop';
    st.zoom = 100;
    st.rot = 0;
    $$('.smp').forEach((b, k) => b.classList.toggle('on', k === i));
    dropState('ok', st.cur, 'Foto berhasil diunggah');
    showRes(i, i);
}
function handleFile(f) {
    if (!f)
        return;
    if (!isSupportedImage(f) || f.size <= 0) {
        clearImageState();
        st.cur = null;
        st.sample = -1;
        $$('.smp').forEach(b => b.classList.remove('on'));
        $('#res').hidden = true;
        return dropState('err', 'File tidak dapat diproses', 'Format harus JPG, JPEG, PNG, atau WEBP, dan gambar tidak boleh rusak. Silakan pilih file lain.');
    }
    const nextUrl = URL.createObjectURL(f);
    const img = new Image();
    img.onload = () => {
        if (!img.naturalWidth || !img.naturalHeight) {
            URL.revokeObjectURL(nextUrl);
            clearImageState();
            st.cur = null;
            st.sample = -1;
            $('#res').hidden = true;
            return dropState('err', 'File tidak dapat diproses', 'Format harus JPG, JPEG, PNG, atau WEBP, dan gambar tidak boleh rusak. Silakan pilih file lain.');
        }
        clearImageState();
        st.imageUrl = nextUrl;
        st.image = img;
        st.cur = f.name;
        st.sample = -1;
        st.marked = false;
        st.stage = 'crop';
        st.zoom = 100;
        st.rot = 0;
        st.crop = { x: 28, y: 20, w: 44, h: 56 };
        $$('.smp').forEach(b => b.classList.remove('on'));
        $('#res').hidden = true;
        $('#sourceImage').src = st.imageUrl;
        $('#sourceImage').hidden = false;
        setHidden($('.demo-leaf'), true);
        dropState('ok', st.cur, 'Foto berhasil diunggah', st.imageUrl);
        location.hash = '#crop';
    };
    img.onerror = () => {
        URL.revokeObjectURL(nextUrl);
        clearImageState();
        st.cur = null;
        st.sample = -1;
        $$('.smp').forEach(b => b.classList.remove('on'));
        $('#res').hidden = true;
        dropState('err', 'File tidak dapat diproses', 'Format harus JPG, JPEG, PNG, atau WEBP, dan gambar tidak boleh rusak. Silakan pilih file lain.');
    };
    img.src = nextUrl;
}
$('#file').onchange = e => {
    const f = e.target.files && e.target.files[0];
    if (f) handleFile(f);
    e.target.value = '';
};
/* Cegah browser membuka file jika jatuh di luar area drop */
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
    if (!st.cur) return;
    const n = (st.cur || '').toLowerCase();
    /* demo: nama file berisi "beda" / "tidak" memicu state hasil lain */
    if (st.sample >= 0)
        showRes(st.sample, st.sample);
    else if (n.includes('beda'))
        showRes(0, 2);
    else if (n.includes('tidak'))
        showRes(-1, -1);
    else
        showRes(0, 0);
};
/* ---------- HASIL PREDIKSI ---------- */
/* Membuat kartu hasil dan menampilkan perbandingan Decision Tree dengan KNN. */
function mcard(cls, name, idx, ms) {
    const x = idx < 0;
    const cropSrc = st.croppedDataUrl || st.imageUrl;
    const media = x
        ? '<div style="margin:auto 0;font-size:56px;color:#d33">&#10005;</div>'
        : cropSrc
            ? `<div class="mc-img"><img src="${cropSrc}" alt="Foto daun hasil crop"/></div>`
            : '<svg viewBox="0 0 200 130"><use href="#leaf"/></svg>';
    return `<div class="c mc ${cls} ${x ? 'x' : ''}"><span class="tg">${name}</span><small class="mut">Spesies Terprediksi</small>
    <div class="sn">${x ? 'Belum Dikenali' : SP[idx].n}</div>${media}
    <div class="tm">&#9201; Waktu Eksekusi: ${ms} ms</div><span class="st ${x ? 'x' : ''}">${x ? '\u2715 Tidak dikenali' : '\u2713 Selesai'}</span></div>`;
}
function showRes(d, k) {
    const same = d === k, unk = d < 0 && k < 0;
    const ban = unk ? ['x', '\u2715', 'Spesies Belum Dapat Dikenali', 'Foto belum dapat dikenali sebagai salah satu dari lima spesies yang tersedia pada sistem.']
        : same ? ['', '\u2713', 'Kedua Model Memberikan Hasil yang Sama', 'KNN dan Decision Tree memprediksi spesies yang sama.']
            : ['w2', '!', 'Hasil Prediksi Berbeda', 'Kedua model memberikan hasil klasifikasi yang berbeda. Hasil perlu diperiksa lebih lanjut.'];
    const feat = FEAT.map(([t, rows]) => `<details><summary>${t}</summary><dl>${rows.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('')}</dl></details>`).join('');
    const origImg = st.imageUrl ? `<img src="${st.imageUrl}" alt="Foto daun asli"/>` : '';
    const segImg = (st.croppedDataUrl || st.imageUrl) ? `<img src="${st.croppedDataUrl || st.imageUrl}" alt="Hasil segmentasi daun"/>` : '';
    $('#res').innerHTML = `<h2>Hasil Segmentasi, Ekstraksi Fitur & Prediksi Kedua Model</h2>
    <div class="rg"><div class="c"><h4>Detail Ekstraksi Fitur</h4>
      <div class="pic"><figure><div>${origImg}</div>Foto Daun Asli</figure><figure><div class="dk">${segImg}</div>Hasil Segmentasi (GrabCut)</figure></div>${feat}
      <p class="sm mut">Indeks Kehijauan (ExG): <b>0.78 (Tinggi)</b></p><button type="button" class="ghost" id="rb">&#8634; Atur ulang bounding box</button></div>
      ${mcard('', 'Decision Tree', d, '12.4')}${mcard('k', 'KNN', k, '28.6')}</div>
    <div class="ban ${ban[0]}"><i>${ban[1]}</i><div><b>${ban[2]}</b><p>${ban[3]}</p></div><a class="o" href="#evaluasi">Lihat Evaluasi Model &rarr;</a></div>`;
    $('#res').hidden = false;
    $('#rb').onclick = () => { st.stage = 'crop'; st.zoom = st.cropZoom || 100; st.segRot = 0; st.marked = false; st.croppedDataUrl = null; location.hash = '#crop'; renderCrop(); };
    $('#res').scrollIntoView({ behavior: 'smooth' });
}
/* ---------- CROP & SEGMENTASI ---------- */
/* Mengatur pemotongan gambar, zoom, rotasi, dan pratinjau segmentasi. */
function renderCrop() {
    const seg = st.stage === 'seg', m = st.marked;
    $('#cT').textContent = seg ? 'Segmentasi Daun' : 'Pilih Daun';
    $('#cL').textContent = seg ? 'Periksa hasil pemisahan daun dari latar belakang sebelum fitur diekstraksi dan diklasifikasi.'
        : m ? 'Area daun utama sudah ditandai. Atur ulang ukuran kotak jika perlu, lalu lanjutkan ke proses segmentasi & klasifikasi.'
            : 'Tandai satu daun utama pada foto agar proses segmentasi dan klasifikasi lebih akurat.';
    $('#cH').textContent = seg ? 'Segmentasi Daun' : 'Tandai Daun (Crop / Bounding Box)';
    $('#cS').textContent = 'Langkah ' + (seg ? 3 : 2) + ' dari 4';
    const lv = seg ? 3 : 2, names = ['Unggah', 'Bounding Box', 'Segmentasi', 'Hasil'];
    $('#steps').innerHTML = names.map((n, i) => {
        const c = i + 1 < lv ? 'done' : i + 1 === lv ? 'cur' : '';
        return `<span class="${c}"><i>${c === 'done' ? '\u2713' : i + 1}</i>${n}</span>${i < 3 ? `<u class="${i + 1 < lv ? 'd' : ''}"></u>` : ''}`;
    }).join('');
    $('#info').textContent = seg ? "Segmentasi berhasil! Daun utama sudah dipisahkan dari latar belakang. Jika hasilnya kurang sesuai, atur ulang bounding box lalu proses kembali."
        : m ? "Area daun sudah ditandai! Tarik titik sudut atau sisi kotak untuk merapikan potongan, lalu tekan 'Proses Daun Terpilih'."
            : 'Klik & seret di foto untuk menandai satu daun utama, atau gunakan Deteksi Daun Otomatis.';
    $('#cv').classList.toggle('seg', seg);
    const dimLabel = st.image ? `${st.image.naturalWidth} \u00D7 ${st.image.naturalHeight} px` : '1920 \u00D7 1280 px';
    $('#cTag').textContent = seg ? 'Hasil segmentasi \u2022 latar dihapus' : `Foto asli \u2022 ${dimLabel}`;
    $('#box').style.display = !seg && m ? 'block' : 'none';
    if (st.image) {
        // Pada tahap crop tampilkan sumber yang sudah diputar sebagai bitmap,
        // sehingga koordinat bounding box sama dengan piksel yang diekstrak.
        const rotated = getRotatedSource();
        $('#sourceImage').src = seg && st.croppedDataUrl
            ? st.croppedDataUrl
            : (st.rot % 360 ? rotated.toDataURL('image/png') : st.imageUrl);
        $('#sourceImage').alt = seg ? 'Hasil crop daun' : 'Foto daun yang sedang dipotong';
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
    $('#pP').textContent = seg ? 'Daun utama dipisahkan dari latar belakang menggunakan metode GrabCut berdasarkan bounding box:'
        : 'Pratinjau area daun yang akan diproses ke tahap segmentasi & klasifikasi:';
    $('#pTag').textContent = seg ? '\u2713 Segmentasi berhasil' : '\u2713 Area siap diproses';
    $('#pTag').parentElement.classList.toggle('seg', seg);
    if (st.image && seg && st.croppedDataUrl) {
        // Tahap segmentasi: canvas preview menyimpan crop final, cukup tampilkan.
        $('#cropPreview').hidden = false;
        setHidden($('.preview-demo-leaf'), true);
    } else if (st.image && st.marked) {
        updateCropPreview();
    } else {
        $('#cropPreview').hidden = true;
        setHidden($('.preview-demo-leaf'), false);
    }
    $('#pD').innerHTML = (seg
        ? [['Status segmentasi:', '\u2713 Berhasil', 1], ['Metode:', 'GrabCut'], ['Fokus objek:', '1 daun utama']]
        : [['Status pilihan:', m ? '\u2713 Siap diproses' : 'Belum ditandai', m], ['Ukuran area:', m ? $('#dim').textContent : '\u2013'], ['Fokus objek:', m ? '1 daun utama' : '\u2013']])
        .map(([a, b, g]) => `<div><dt>${a}</dt><dd class="${g ? 'g' : ''}">${b}</dd></div>`).join('');
    $('#tips').innerHTML = seg
        ? "<b>Jika hasil kurang sesuai:</b><ul><li>Tekan 'Atur Ulang Bounding Box'</li><li>Pastikan seluruh tepi daun ada di dalam kotak</li><li>Hindari daun lain masuk ke dalam kotak</li></ul>"
        : '<b>Tips mudah menandai daun:</b><ul><li>Pastikan seluruh tepi & ujung daun terlihat</li><li>Sisakan sedikit ruang di sekeliling daun</li><li>Hindari daun lain atau jari masuk kotak</li></ul>';
}
function applyZoom() {
    const seg = st.stage === 'seg';
    // Tahap crop: rotasi sudah "dibakar" ke bitmap sumber. Tahap segmentasi: rotasi hanya tampilan.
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
    st.rot = 0; setZ(100);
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
    const iw = st.image.naturalWidth, ih = st.image.naturalHeight;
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
// Hitung posisi gambar yang benar-benar terlihat di dalam area editor
// (memperhitungkan ruang kosong akibat object-fit: contain, zoom, dan rotasi).
function getImageCropRect() {
    const src = getRotatedSource();
    if (!src) return null;
    const stageRect = $('#cv').getBoundingClientRect();
    if (!stageRect.width || !stageRect.height) return null;
    const iw = src.naturalWidth || src.width;
    const ih = src.naturalHeight || src.height;
    const baseScale = Math.min(stageRect.width / iw, stageRect.height / ih);
    const scale = baseScale * (st.zoom / 100);
    const shownW = iw * scale, shownH = ih * scale;
    return {
        src, scale, iw, ih,
        left: (stageRect.width - shownW) / 2,
        top: (stageRect.height - shownH) / 2,
        width: shownW, height: shownH,
        stageWidth: stageRect.width, stageHeight: stageRect.height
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
    const b = $('#box'), c = st.crop;
    b.style.left = c.x + '%'; b.style.top = c.y + '%';
    b.style.width = c.w + '%'; b.style.height = c.h + '%';
    if (st.image) {
        const px = getSelectedImagePixels();
        $('#dim').textContent = px ? `${px.sw} \u00D7 ${px.sh} px` : 'Area di luar foto';
    } else {
        $('#dim').textContent = `${Math.round(1920 * c.w / 100)} \u00D7 ${Math.round(1280 * c.h / 100)} px`;
    }
}
function updateCropPreview(skipUrl) {
    const canvas = $('#cropPreview');
    // Hasil crop bersifat final saat tahap segmentasi; jangan dihitung ulang.
    if (!st.image || st.stage !== 'crop' || !st.marked) return;
    const px = getSelectedImagePixels();
    if (!px) {
        canvas.hidden = true;
        setHidden($('.preview-demo-leaf'), false);
        st.croppedDataUrl = null;
        return;
    }
    // Simpan resolusi crop yang memadai; CSS hanya mengecilkan tampilan (object-fit: contain),
    // sehingga rasio gambar tidak berubah dan detail tidak cepat hilang.
    const maxW = 1600, maxH = 1200;
    const ratio = Math.min(maxW / px.sw, maxH / px.sh, 1);
    canvas.width = Math.max(1, Math.round(px.sw * ratio));
    canvas.height = Math.max(1, Math.round(px.sh * ratio));
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(px.src, px.sx, px.sy, px.sw, px.sh, 0, 0, canvas.width, canvas.height);
    // PNG baru dibuat saat bukan sedang menyeret (supaya tetap real-time & ringan)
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
    if (full) st.zoom = 100; // pilih seluruh foto = tampilkan foto utuh tanpa zoom
    st.crop = full ? { x: 0, y: 0, w: 100, h: 100 } : { x: 28, y: 20, w: 44, h: 56 };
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
    } else if (st.marked) {
        st.marked = false;
        st.croppedDataUrl = null;
    } else {
        return mark(false);
    }
    renderCrop();
};
// Kembali dari segmentasi ke crop: pulihkan zoom saat crop dibuat agar kotak tetap akurat.
function leaveSeg() {
    st.stage = 'crop';
    st.zoom = st.cropZoom || 100;
    st.segRot = 0;
}
// Masuk ke segmentasi: crop dikunci, gambar segmentasi ditampilkan pas (fit) di editor.
function enterSeg() {
    updateCropPreview();            // finalisasi crop dari kotak yang ada sekarang
    st.cropZoom = st.zoom;          // ingat zoom crop untuk tombol "kembali"
    st.stage = 'seg';
    st.zoom = 100;                  // mulai pas layar sesuai ukuran hasil crop
    st.segRot = 0;
    renderCrop();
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
    st.crop = { x: 0, y: 0, w: 100, h: 100 };
    st.marked = true;
    enterSeg();
};
$('#next').onclick = () => {
    if (st.stage === 'crop') {
        enterSeg();
        window.scrollTo(0, 0);
    } else {
        st.after = () => { syncUploadView(); $('#proses').click(); };
        location.hash = '#upload';
    }
};
addEventListener('resize', () => {
    if (location.hash === '#crop' && st.image && st.marked && st.stage === 'crop') {
        applyCropBox();
        updateCropPreview();
    }
});
/* ---------- EVALUASI MODEL ---------- */
/* Menampilkan metrik evaluasi dan visualisasi perbandingan kedua model. */
$('#metrics').innerHTML = MET.map((t, i) => i === 0
    ? `<div class="m big"><h4>Accuracy (Akurasi)<span>KNN unggul</span></h4><div class="n">${DT[i].toFixed(2)}%</div><small>Decision Tree</small><div class="n k">${KNN[i].toFixed(2)}%</div><small>KNN</small></div>`
    : `<div class="m"><h4>${t === 'Precision' ? 'Precision (Presisi)' : t === 'Recall' ? 'Recall (Sensitivitas)' : t}</h4><div class="n">${DT[i].toFixed(2)}%</div><small>Decision Tree</small><div class="n k">${KNN[i].toFixed(2)}%</div><small>KNN</small></div>`).join('');
$$('.m').forEach(m => m.onclick = () => $('#tbl').scrollIntoView({ behavior: 'smooth', block: 'center' }));
$('#tbl').innerHTML = '<tr><th>Parameter Evaluasi</th><th>Decision Tree</th><th>K-Nearest Neighbors</th><th>Keterangan</th></tr>' +
    MET.map((_, i) => `<tr><td>${MET_LONG[i]}</td><td>${DT[i].toFixed(2)}%</td><td>${KNN[i].toFixed(2)}%</td><td>${MET_NOTE[i]}</td></tr>`).join('');
$('#chart').innerHTML = `<div class="ch">${[100, 75, 50, 25, 0].map((v, i) => `<span class="y" style="top:${i * 25}%;transform:translateY(-50%)">${v}%</span>`).join('')}
  ${MET.map((_, i) => `<div class="g"><div class="bar" style="height:${DT[i] * 2}px;background:var(--teal)"><b>${DT[i].toFixed(2)}</b></div><div class="bar" style="height:${KNN[i] * 2}px;background:var(--bl)"><b>${KNN[i].toFixed(2)}</b></div></div>`).join('')}</div>
  <div class="cl">${MET.map(m => `<span>${m}</span>`).join('')}</div>`;
const ABBR = ['Bru', 'Lum', 'Rhi', 'Son', 'Xyl'], FULL = ['Bruguiera', 'Lumnitzera', 'Rhizophora', 'Sonneratia', 'Xylocarpus'];
const cm = (t, M) => `<div class="cm"><h4>${t}</h4><p>Baris = kelas asli, kolom = kelas prediksi. Nilai contoh desain (akan diganti hasil asli dari notebook).</p>
  <div class="g5"><span></span>${ABBR.map(a => `<span>${a}</span>`).join('')}${M.map((r, i) => `<span style="text-align:left">${FULL[i]}</span>` + r.map((v, j) => `<s style="${i === j ? 'background:#0f766e;color:#fff' : v >= 2 ? 'background:#f8cfcb' : v === 1 ? 'background:#fdeceb' : 'color:#9ab;background:#f6f9f8'}">${v}</s>`).join('')).join('')}</div></div>`;
$('#cms').innerHTML = cm('Confusion Matrix KNN', CM_K) + cm('Confusion Matrix Decision Tree', CM_D);
route();


/* ---------- EDITOR CROP INTERAKTIF ---------- */
/* Memungkinkan pengguna menggambar, memindahkan, dan mengubah ukuran kotak crop. */
(() => {
  const box = $('#box'), stage = $('#cv');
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
    e.preventDefault(); e.stopPropagation();
    const handle = e.target.closest('i');
    const rect = stage.getBoundingClientRect();
    action = {
      type: handle ? 'resize' : 'move',
      handle: handle ? [...box.querySelectorAll('i')].indexOf(handle) : -1,
      x: e.clientX, y: e.clientY, rect,
      crop: {...st.crop}
    };
    box.setPointerCapture(e.pointerId);
  });
  box.addEventListener('pointermove', e => {
    if (!action) return;
    const dx = (e.clientX - action.x) / action.rect.width * 100;
    const dy = (e.clientY - action.y) / action.rect.height * 100;
    let {x, y, w, h} = action.crop;
    if (action.type === 'move') {
      x = clamp(x + dx, 0, 100 - w); y = clamp(y + dy, 0, 100 - h);
    } else {
      const k = action.handle;
      if ([0, 2, 6].includes(k)) { const nx = clamp(x + dx, 0, x + w - 4); w += x - nx; x = nx; }
      if ([1, 3, 7].includes(k)) w = clamp(w + dx, 4, 100 - x);
      if ([0, 1, 4].includes(k)) { const ny = clamp(y + dy, 0, y + h - 4); h += y - ny; y = ny; }
      if ([2, 3, 5].includes(k)) h = clamp(h + dy, 4, 100 - y);
    }
    st.crop = {x, y, w, h};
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
