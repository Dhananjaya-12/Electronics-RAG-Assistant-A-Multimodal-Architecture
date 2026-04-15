document.addEventListener('DOMContentLoaded', () => {
    // ── State ─────────────────────────────────────────────────────────────
    let categories = [];
    let state = {
        top_k: 7,
        category: null,
        showImages: true,
        systemPrompt: "",
        stagedImage: null
    };

    // ── DOM Elements ──────────────────────────────────────────────────────
    const els = {
        // Settings
        topKInput: document.getElementById('top_k'),
        topKVal: document.getElementById('top_k_val'),
        catSelect: document.getElementById('category_select'),
        showImages: document.getElementById('show_images'),
        sysPrompt: document.getElementById('system_prompt'),

        // Chat Area
        chatHistory: document.getElementById('chat_history'),
        chatInput: document.getElementById('chat_input'),
        sendBtn: document.getElementById('send_btn'),

        // Image Attachment
        fileInput: document.getElementById('file_input'),
        stagedImageContainer: document.getElementById('staged_image_container'),
        stagedImagePreview: document.getElementById('staged_image_preview'),
        removeStagedBtn: document.getElementById('remove_staged_image'),

        // Templates
        productTemplate: document.getElementById('product_card_template')
    };

    // ── Initialization ────────────────────────────────────────────────────

    fetch('/api/categories')
        .then(res => res.json())
        .then(data => {
            categories = data.categories || [];
            categories.forEach(cat => {
                const opt = document.createElement('option');
                opt.value = cat;
                opt.innerText = cat;
                els.catSelect.appendChild(opt);
            });
        })
        .catch(err => console.error("Could not load categories", err));

    // Input Syncer
    els.topKInput.addEventListener('input', (e) => {
        state.top_k = parseInt(e.target.value);
        els.topKVal.innerText = state.top_k;
    });
    els.catSelect.addEventListener('change', (e) => {
        state.category = e.target.value === "(none)" ? null : e.target.value;
    });
    els.showImages.addEventListener('change', (e) => {
        state.showImages = e.target.checked;
    });
    els.sysPrompt.addEventListener('input', (e) => {
        state.systemPrompt = e.target.value;
    });

    // Auto-expand Textarea
    els.chatInput.addEventListener('input', function () {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';
    });

    // Send on Enter (Shift+Enter for newline)
    els.chatInput.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // ── Image Staging ──────────────────────────────────────────────────────

    const stageFile = (file) => {
        if (!file || !file.type.startsWith('image/')) return;
        state.stagedImage = file;

        const reader = new FileReader();
        reader.onload = (e) => {
            els.stagedImagePreview.src = e.target.result;
            els.stagedImageContainer.classList.remove('hidden');
        };
        reader.readAsDataURL(file);
    };

    els.fileInput.addEventListener('change', (e) => stageFile(e.target.files[0]));

    els.removeStagedBtn.addEventListener('click', () => {
        state.stagedImage = null;
        els.fileInput.value = '';
        els.stagedImageContainer.classList.add('hidden');
    });

    // ── Chat UI Helpers ───────────────────────────────────────────────────

    function scrollToBottom() {
        els.chatHistory.scrollTop = els.chatHistory.scrollHeight;
    }

    function appendUserMessage(text, imageSrc) {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message user';

        let contentHtml = `<div class="msg-content">`;
        if (imageSrc) {
            contentHtml += `<img src="${imageSrc}" class="user-img-attachment">`;
        }
        if (text) {
            contentHtml += `<div>${text}</div>`;
        }
        contentHtml += `</div><div class="avatar">U</div>`;

        msgDiv.innerHTML = contentHtml;
        els.chatHistory.appendChild(msgDiv);
        scrollToBottom();
    }

    function appendAssistantSkeleton() {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message assistant loading-skeleton';
        msgDiv.innerHTML = `
            <div class="avatar">🤖</div>
            <div class="msg-content">
                <div class="typing-indicator">
                    <span></span><span></span><span></span>
                </div>
            </div>
        `;
        els.chatHistory.appendChild(msgDiv);
        scrollToBottom();
        return msgDiv;
    }

    function populateAssistantMessage(wrapper, data) {
        wrapper.classList.remove('loading-skeleton');
        const contentDiv = wrapper.querySelector('.msg-content');
        contentDiv.innerHTML = ''; // Clear skeleton

        // If it was an image search, display what was detected
        if (data.search_query) {
            contentDiv.innerHTML += `
                <div class="image-query-chip">
                    📸 <strong>Detected:</strong> ${data.caption || 'Product'} <br>
                    🔍 <strong>Searched:</strong> ${data.search_query}
                </div>
            `;
        }

        // Markdown content
        const markdownDiv = document.createElement('div');
        markdownDiv.innerHTML = marked.parse(data.answer || "Sorry, I couldn't process that.");
        contentDiv.appendChild(markdownDiv);

        // Products Grid
        if (data.retrieved && data.retrieved.length > 0) {
            const gridDiv = document.createElement('div');
            gridDiv.className = 'products-grid';

            data.retrieved.forEach(p => {
                const clone = els.productTemplate.content.cloneNode(true);

                const srcBadge = clone.querySelector('.source-badge');
                srcBadge.classList.add(p.source);
                srcBadge.innerText = p.source === 'google' ? 'Google Store' : 'Amazon';

                clone.querySelector('.category-badge').innerText = p.category;
                clone.querySelector('.product-title').innerText = p.product_name;
                clone.querySelector('.product-section').innerText = p.section_name;
                clone.querySelector('.chunk-quote').innerText = '"' + p.chunk_text + '"';

                if (p.price) clone.querySelector('.price').innerText = '💰 ' + p.price;
                if (p.rating) clone.querySelector('.rating').innerText = `⭐ ${p.rating}`;

                const imgContainer = clone.querySelector('.card-images');
                if (state.showImages && p.image_urls && p.image_urls.length > 0) {
                    const img = document.createElement('img');
                    img.src = p.image_urls[0];
                    imgContainer.appendChild(img);
                }

                gridDiv.appendChild(clone);
            });
            contentDiv.appendChild(gridDiv);
        }

        scrollToBottom();
    }

    // ── Sending Message ───────────────────────────────────────────────────

    async function sendMessage() {
        const textQuery = els.chatInput.value.trim();
        const hasImage = !!state.stagedImage;

        if (!textQuery && !hasImage) return;

        // UI Prep
        const imageSrc = hasImage ? els.stagedImagePreview.src : null;
        const savedImageFile = state.stagedImage; // Save reference before resetting

        appendUserMessage(textQuery, imageSrc);
        const typingWrapper = appendAssistantSkeleton();

        // Reset Inputs
        els.chatInput.value = '';
        els.chatInput.style.height = 'auto';
        if (hasImage) els.removeStagedBtn.click(); // resets state and hides

        try {
            let res;
            if (hasImage) {
                // Ignore textQuery for actual search logic if there's an image, since our backend 
                // image search relies solely on the generated caption as the query right now.
                const formData = new FormData();
                formData.append('image', savedImageFile);
                formData.append('top_k', state.top_k);
                if (state.category) formData.append('category', state.category);

                res = await fetch('/api/search/image', {
                    method: 'POST',
                    body: formData
                });
            } else {
                res = await fetch('/api/search', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        query: textQuery,
                        top_k: state.top_k,
                        category: state.category,
                        system_prompt: state.systemPrompt
                    })
                });
            }

            const data = await res.json();
            populateAssistantMessage(typingWrapper, data);

        } catch (err) {
            console.error("Chat Error:", err);
            typingWrapper.querySelector('.msg-content').innerHTML = `
                <div style="color: #ef4444;">Error: Could not connect to the server.</div>
            `;
            scrollToBottom();
        }
    }

    els.sendBtn.addEventListener('click', sendMessage);

});
