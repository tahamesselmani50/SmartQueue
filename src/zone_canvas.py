import streamlit as st


zone_canvas = st.components.v2.component(
    "smartqueue_zone_canvas",
    html="""
        <canvas id="scene" aria-label="Image de reference pour dessiner les zones"></canvas>
        <div class="actions">
            <button id="undo" type="button">Retirer le dernier point</button>
            <button id="clear" type="button">Effacer le contour</button>
            <button id="confirm" type="button">Valider le polygone</button>
        </div>
    """,
    css="""
        canvas { display: block; width: 100%; height: auto; border-radius: 8px; cursor: crosshair; }
        .actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
        button {
            background: var(--st-secondary-background-color, #f5f5f5);
            color: var(--st-text-color, #202124);
            border: 1px solid currentColor;
            border-radius: 6px;
            padding: 6px 10px;
            cursor: pointer;
        }
        button:disabled { opacity: 0.5; cursor: default; }
    """,
    js="""
        export default function({ parentElement, data, setStateValue }) {
            const canvas = parentElement.querySelector("#scene");
            const context = canvas.getContext("2d");
            const confirm = parentElement.querySelector("#confirm");
            const image = new Image();
            const colors = {
                entry: "#36baff", waiting: "#ffce45",
                service: "#44d27c", exit: "#f286ce"
            };

            canvas.width = data.width;
            canvas.height = data.height;
            const draft = (data.zones[data.active] || []).map(point => [...point]);

            function drawPolygon(points, color) {
                if (points.length === 0) return;
                context.beginPath();
                context.moveTo(...points[0]);
                points.slice(1).forEach(point => context.lineTo(...point));
                if (points.length >= 3) {
                    context.closePath();
                    context.fillStyle = color + "30";
                    context.fill();
                }
                context.lineWidth = 3;
                context.strokeStyle = color;
                context.stroke();

                for (const [x, y] of points) {
                    context.beginPath();
                    context.arc(x, y, 5, 0, Math.PI * 2);
                    context.fillStyle = color;
                    context.fill();
                }
            }

            function render() {
                confirm.disabled = draft.length < 3;
                if (!image.complete || !image.naturalWidth) return;
                context.clearRect(0, 0, canvas.width, canvas.height);
                context.drawImage(image, 0, 0, canvas.width, canvas.height);
                for (const [zone, points] of Object.entries(data.zones)) {
                    if (zone !== data.active) drawPolygon(points, colors[zone]);
                }
                drawPolygon(draft, colors[data.active]);
            }

            canvas.onclick = event => {
                const rect = canvas.getBoundingClientRect();
                const x = Math.floor((event.clientX - rect.left) * canvas.width / rect.width);
                const y = Math.floor((event.clientY - rect.top) * canvas.height / rect.height);
                if (x >= 0 && x < canvas.width && y >= 0 && y < canvas.height) {
                    draft.push([x, y]);
                    render();
                }
            };
            parentElement.querySelector("#undo").onclick = () => {
                draft.pop();
                render();
            };
            parentElement.querySelector("#clear").onclick = () => {
                draft.length = 0;
                render();
            };
            confirm.onclick = () => {
                setStateValue("polygon", { points: draft, revision: Date.now() });
            };

            image.onload = render;
            image.src = data.image;
            render();
            return () => { image.onload = null; };
        }
    """,
)
