// === GLOBAL VARIABLES ===
let neurons = [];
let stimulators = [];
let outputs = []; // Array of OutputDisplay objects
let probes = []; // Array of OscilloscopeProbe objects
let notes = []; // Array of Note objects
let synapses = [];
let mode = 'move'; // 'move', 'neuron', 'synapse', 'stimulator', 'button', 'output', 'probe', 'note', 'gate'
let isPlaying = true;
let selectedElement = null; // Neuron, Synapse, Stimulator, ManualButton
let buttons = []; // Array of ManualButton objects
let tempConnectionStart = null; // For drag-creating synapses
let noteSelection = []; // Temporary array for selecting neurons for a new note

// Multi-select
let multiSelection = []; // Array of selected elements (neurons, stimulators, outputs)
let selectionBox = null; // { startX, startY, endX, endY } for rubber-band
let clipboard = null; // Serialized circuit fragment for copy/paste
let isMultiDragging = false;
let multiDragStart = null;

let injectModeEnabled = false;      // toggled from toolbar UI
let injectKeyHeld = false;          // true while Space is down
let injectRadius = 80;              // pixels around mouse
let injectStrength = 1.0;           // base current per neuron at center

let simTime = 0;
let simSpeed = 1;
let simAccumulator = 0;
let showSynapses = true;
let showParticles = true;

// RPE (Reward-Prediction Error) — Three-Factor Plasticity
let rpeSourceNeuron = null;    // Cached reference to DA neuron (set via setRPESource)
let rpeSourceNeuronId = null;  // ID for serialization
let rpeSignal = 0;             // Current RPE value (DA neuron voltage)
let rpeLearningRate = 0.01;    // λ — global RPE learning rate
let rpeTraceDecay = 0.95;      // γ — eligibility trace decay per timestep
let rpeTraceEta = 1.0;         // η — spike contribution scale

// The classic conditioning preset is a discrete-event TD(0) rate model.
// Its four readout nodes are not LIF neurons; the rest of the editor remains LIF.
let classicRPE = null;
const CLASSIC_CUE_DELAY = 90, CLASSIC_FLASH_TICKS = 24, CLASSIC_TRIAL_END = 135;
const CLASSIC_ROLES = ['cue', 'value', 'reward', 'da'];
const CLASSIC_LABELS = { cue:'Cue', value:'Learned prediction', reward:'Reward', da:'DA / RPE' };

function classicParts(model = classicRPE) {
    return model && CLASSIC_ROLES.every(role => neurons.includes(model.nodes[role])) &&
        model.edges.every(edge => synapses.includes(edge));
}
function classicIsNode(n) {
    return classicRPE && CLASSIC_ROLES.some(role => classicRPE.nodes[role] === n);
}
function classicIsEdge(s) { return classicRPE && classicRPE.edges.includes(s); }
function configureClassic(nodes, edges, alpha = .3) {
    classicRPE = { nodes, edges, weightEdge: edges[0], alpha, trial: null,
        queued: 0, completed: 0, last: null, history: [], signal: 0, cue: 0, reward: 0, prediction: 0 };
    // These are rate readouts, not physical membrane voltages.
    for (const n of Object.values(nodes)) {
        n.bias = n.voltage = 0; n.thresh = 2; n.didSpike = false; n.history.fill(0);
    }
    for (const s of edges) s.plasticityMode = 'off';
    rpeSourceNeuron = nodes.da; rpeSourceNeuronId = nodes.da.id; rpeSignal = 0;
    refreshRPEPanel();
}
function beginClassicTrial(kind) {
    const model = classicRPE;
    if (!classicParts() || model.trial || !['rewarded','omitted','unexpected'].includes(kind)) return false;
    const hasCue = kind !== 'unexpected';
    const weight = model.weightEdge.weight;
    model.trial = { kind, tick: 0, hasCue, prediction: hasCue ? weight : 0,
        cueError: hasCue ? weight : 0, outcomeError: null };
    return true;
}
window.startClassicTrial = function(kind) {
    if (!classicRPE || classicRPE.queued) return;
    if (beginClassicTrial(kind) && !isPlaying) togglePlay();
    refreshClassicPanel();
};
window.trainClassic = function() {
    if (!classicParts() || classicRPE.trial || classicRPE.queued) return;
    if (beginClassicTrial('rewarded')) classicRPE.queued = 9;
    if (!isPlaying) togglePlay();
    refreshClassicPanel();
};
window.resetClassicLearning = function() {
    if (!classicParts() || classicRPE.trial || classicRPE.queued) return;
    const m = classicRPE;
    m.weightEdge.weight = 0; m.completed = 0; m.last = null; m.history = [];
    m.signal = m.cue = m.reward = m.prediction = 0;
    updateClassicReadouts(m);
    refreshClassicPanel();
};
window.setClassicAlpha = function(value) {
    if (classicParts() && !classicRPE.trial && !classicRPE.queued)
        classicRPE.alpha = Math.max(.05, Math.min(1, Number(value) || .3));
    refreshClassicPanel();
};
function updateClassicReadouts(model) {
    const vals = { cue:model.cue, value:model.prediction, reward:model.reward, da:model.signal };
    for (const role of CLASSIC_ROLES) {
        const n = model.nodes[role]; n.voltage = vals[role];
        n.didSpike = false; n.spikeTimer = 0;
        n.history.push(n.voltage);
        if (n.history.length > 100) n.history.shift();
    }
    rpeSignal = model.signal;
}
function updateClassicRPE() {
    if (!classicParts()) return;
    const m = classicRPE;
    m.signal = m.cue = m.reward = m.prediction = 0;
    const t = m.trial;
    if (t) {
        // With gamma=1 per event, V(baseline)=V(terminal)=0.
        // Cue arrival: 0 + V(cue) - 0. Outcome: r + 0 - V(cue).
        // The intervening delay is one state, not 90 artificial TD updates.
        if (t.tick < CLASSIC_FLASH_TICKS && t.hasCue) {
            m.cue = 1; m.signal = t.cueError;
        }
        if (t.hasCue && t.tick < CLASSIC_CUE_DELAY) m.prediction = t.prediction;
        if (t.tick === CLASSIC_CUE_DELAY) {
            const reward = t.kind === 'omitted' ? 0 : 1;
            t.outcomeError = reward - t.prediction;
            // Only the predictive cue state learns; an uncued reward does not train it.
            if (t.hasCue) m.weightEdge.weight += m.alpha * t.outcomeError;
            m.last = { kind:t.kind, cue:t.cueError, outcome:t.outcomeError, weight:m.weightEdge.weight };
            m.history.push(m.last);
            if (m.history.length > 10) m.history.shift();
            m.completed++;
        }
        if (t.tick >= CLASSIC_CUE_DELAY && t.tick < CLASSIC_CUE_DELAY + CLASSIC_FLASH_TICKS) {
            m.reward = t.kind === 'omitted' ? 0 : 1;
            m.signal = t.outcomeError;
        }
        t.tick++;
        if (t.tick >= CLASSIC_TRIAL_END) {
            m.trial = null;
            if (m.queued > 0) { m.queued--; beginClassicTrial('rewarded'); }
        }
    }
    updateClassicReadouts(m);
}
function refreshClassicPanel() {
    const panel = document.getElementById('classic-rpe-panel');
    if (!panel) return;
    panel.style.display = classicParts() ? 'block' : 'none';
    if (!classicParts()) return;
    const m = classicRPE, busy = !!m.trial || m.queued > 0;
    const t = m.trial;
    const fmt = v => (v > 0 ? '+' : '') + (Math.abs(v) < .0005 ? 0 : v).toFixed(3);
    const set = (id, value) => {
        const el = document.getElementById(id); if (el && el.innerText !== value) el.innerText = value;
    };
    set('classic-trials', String(m.completed));
    set('classic-value', m.weightEdge.weight.toFixed(3));
    set('classic-cue-error', m.last ? fmt(m.last.cue) : '—');
    set('classic-outcome-error', m.last ? fmt(m.last.outcome) : '—');
    set('classic-signal', fmt(m.signal));
    set('classic-status', t ? (t.tick < CLASSIC_CUE_DELAY ?
        (t.hasCue ? 'Cue → waiting for outcome' : 'No cue → waiting for reward') :
        (t.kind === 'omitted' ? 'Expected reward omitted' : 'Reward delivered')) : 'Ready for next trial');
    const live = document.getElementById('classic-signal');
    if (live) live.style.color = m.signal > 1e-6 ? '#4ade80' : m.signal < -1e-6 ? '#fb7185' : '#cbd5e1';
    const meter = document.getElementById('classic-progress');
    if (meter) meter.value = t ? Math.min(t.tick,CLASSIC_TRIAL_END) : 0;
    const alpha = document.getElementById('classic-alpha');
    if (alpha) { alpha.disabled = busy; if (!busy) alpha.value = m.alpha; }
    set('classic-alpha-value', m.alpha.toFixed(2));
    for (const id of ['classic-pair','classic-omit','classic-unexpected','classic-train','classic-reset']) {
        const b = document.getElementById(id); if (b) b.disabled = busy;
    }
    // Keep signed event responses visible after the brief live pulse.
    const rows = document.getElementById('classic-history');
    if (rows) {
        const data = m.history.map((h,i) => {
            const label = {rewarded:'Cue + reward', omitted:'Omitted', unexpected:'No cue'}[h.kind];
            return '<tr><td>'+ (m.completed-m.history.length+i+1) +'</td><td>'+label+'</td><td>'+fmt(h.cue)+
                '</td><td>'+fmt(h.outcome)+'</td></tr>';
        }).reverse().join('');
        if (rows._history !== data) { rows.innerHTML = data; rows._history = data; }
    }
}
function classicSaveData() {
    if (!classicParts()) return undefined;
    return {version:1, alpha:classicRPE.alpha,
        nodeIds:Object.fromEntries(CLASSIC_ROLES.map(role => [role,classicRPE.nodes[role].id]))};
}
function loadClassicData(data) {
    if (!data || data.version !== 1 || !Number.isFinite(data.alpha) || data.alpha < .05 || data.alpha > 1)
        throw Error('Invalid classic RPE settings');
    const nodes = Object.fromEntries(CLASSIC_ROLES.map(role => [role,neurons.find(n => n.id === data.nodeIds?.[role])]));
    if (Object.values(nodes).some(n=>!n) || new Set(Object.values(nodes)).size !== 4)
        throw Error('Missing or duplicate classic RPE nodes');
    const edges = [[nodes.cue,nodes.value],[nodes.value,nodes.da],[nodes.reward,nodes.da]]
        .map(([from,to])=>synapses.find(s=>s.from===from&&s.to===to));
    if (edges.some(e=>!e) || !Number.isFinite(edges[0].weight) || edges[0].weight < 0 || edges[0].weight > 1)
        throw Error('Invalid classic RPE connections or learned value');
    configureClassic(nodes,edges,data.alpha);
}


// Undo history: records user edits, not simulation frames or learned weight drift.
const undoHistory = [];
const MAX_UNDO = 50;
let pointerEdit = null;
let parameterEdit = null;
function pushUndo(fn) {
    undoHistory.push(fn);
    if (undoHistory.length > MAX_UNDO) undoHistory.shift();
    const button = document.getElementById('btn-undo');
    if (button) button.disabled = false;
}
function captureEdit() {
    const lists = [neurons, stimulators, buttons, outputs, probes, notes, synapses].map(a => a.slice());
    return {
        lists,
        positions: lists.slice(0, 6).flat().map(o => [o, o.x, o.y]),
        links: notes.map(n => [n, n.targetIds.slice()]),
        source: rpeSourceNeuron, sourceId: rpeSourceNeuronId, classic: classicRPE,
        globals: [rpeLearningRate, rpeTraceDecay, rpeTraceEta]
    };
}
function sameList(a,b) { return a.length === b.length && a.every((v,i) => v === b[i]); }
function commitEdit(before) {
    if (!before) return;
    const current = [neurons, stimulators, buttons, outputs, probes, notes, synapses];
    const changedLists = before.lists.some((a,i) => !sameList(a,current[i]));
    const changedPositions = before.positions.filter(([o,x,y]) => o.x !== x || o.y !== y);
    const changedLinks = before.links.filter(([n,ids]) => !sameList(ids,n.targetIds));
    const changedSource = before.source !== rpeSourceNeuron;
    const changedClassic = before.classic !== classicRPE;
    const changedGlobals = !sameList(before.globals,[rpeLearningRate,rpeTraceDecay,rpeTraceEta]);
    if (!changedLists && !changedPositions.length && !changedLinks.length && !changedSource && !changedGlobals && !changedClassic) return;
    pushUndo(() => {
        if (changedLists) {
            [neurons, stimulators, buttons, outputs, probes, notes, synapses] = before.lists.map(a => a.slice());
        }
        for (const [o,x,y] of changedPositions) { o.x=x; o.y=y; }
        for (const [n,ids] of changedLinks) n.targetIds=ids.slice();
        if (changedSource) {
            rpeSourceNeuron=before.source; rpeSourceNeuronId=before.sourceId;
            rpeSignal = rpeSourceNeuron ? rpeSourceNeuron.voltage : 0;
        }
        if (changedClassic) classicRPE = before.classic;
        if (changedGlobals) [rpeLearningRate,rpeTraceDecay,rpeTraceEta]=before.globals;
    });
}
function recordParam(object,key,newValue) {
    if (!object || Object.is(object[key],newValue)) return;
    // Coalesce continuous slider input until a change/blur or another edit.
    if (parameterEdit && parameterEdit.object === object && parameterEdit.key === key) return;
    const oldValue=object[key];
    const oldPolarity=object instanceof Synapse ? object.plasticityPolarity : null;
    parameterEdit={object,key};
    pushUndo(() => {
        object[key]=oldValue;
        if (object instanceof Synapse && key==="weight") object.plasticityPolarity=oldPolarity;
        if (object instanceof Synapse && (key==='plasticityMode'||key==='rpeTraceMode')) {
            object.preTrace=object.postTrace=object.eligibilityTrace=0;
        }
    });
}
function textEntry(el) {
    return !!el && (el.isContentEditable || el.tagName === 'TEXTAREA' ||
        (el.tagName === 'INPUT' && !['range','checkbox','radio','button'].includes(el.type)));
}
function undoEdit() {
    parameterEdit = null;
    if (!undoHistory.length) return false;
    undoHistory.pop()();
    pointerEdit=null; tempConnectionStart=null; selectionBox=null;
    isPanning=false; isMultiDragging=false; noteSelection=[];
    if (selectedElement && ![...neurons,...stimulators,...buttons,...outputs,...probes,...notes,...synapses].includes(selectedElement)) selectedElement=null;
    multiSelection=[];
    selectElement(selectedElement);
    refreshRPEPanel();
    const button = document.getElementById('btn-undo');
    if (button) button.disabled = undoHistory.length === 0;
    return true;
}
window.undoEdit=undoEdit;

function resetCircuit() {
    const before=captureEdit(); resetSim(); commitEdit(before);
}

// Viewport
let viewOffset = { x: 0, y: 0 };
let zoomLevel = 1.0;
let isPanning = false;
let lastMouse = { x: 0, y: 0 };

// Helper: convert screen coordinates to world coordinates (accounts for pan + zoom)
function screenToWorld(sx, sy) {
    return {
        x: (sx - viewOffset.x) / zoomLevel,
        y: (sy - viewOffset.y) / zoomLevel
    };
}

// Colors
const C_BG = [15, 23, 42];
const C_GRID = [30, 41, 59];
const C_NEURON_BASE = [30, 41, 59];
const C_NEURON_STROKE = [148, 163, 184];
const C_SPIKE = [255, 255, 255];
const C_EXC = [34, 197, 94]; // Green
const C_INH = [239, 68, 68]; // Red
const C_ACCENT = [56, 189, 248];

// === P5.JS SETUP & DRAW ===

function setup() {
    let canvas = createCanvas(windowWidth, windowHeight);
    canvas.parent('canvas-container');
    frameRate(60);

    // Initial Demo
    loadPreset('chain');
    undoHistory.length=0;
    const b=document.getElementById('btn-undo'); if(b) b.disabled=true;
}

function windowResized() {
    resizeCanvas(windowWidth, windowHeight);
}

function draw() {
    background(C_BG);
    background(C_BG);

    push();
    translate(viewOffset.x, viewOffset.y);
    scale(zoomLevel);

    drawGrid();

    // Physics Update — accumulator allows fractional speeds (< 1x)
    if (isPlaying) {
        simAccumulator += simSpeed;
        while (simAccumulator >= 1) {
            updateSimulation();
            simAccumulator -= 1;
        }
    }

    // Draw Synapses
    if (showSynapses) {
        for (let s of synapses) {
            s.display();
            if (classicIsEdge(s)) {
                const i = classicRPE.edges.indexOf(s);
                const label = [ 'w = '+s.weight.toFixed(3), 'V(new) − V(old)', '+ actual reward' ][i];
                push(); noStroke(); fill(C_BG);
                const x = (s.from.x+s.to.x)/2 + (i===1?0:65), y = (s.from.y+s.to.y)/2 + (i===1?-16:0);
                textSize(11); rectMode(CENTER); rect(x,y,textWidth(label)+10,18,4); rectMode(CORNER);
                fill(225); textAlign(CENTER,CENTER); text(label,x,y); pop();
            }
        }
    }

    // Transformed mouse coordinates.
    let mx = (mouseX - viewOffset.x) / zoomLevel;
    let my = (mouseY - viewOffset.y) / zoomLevel;

    // Draw Drag Line for new connection
    if (mode === 'synapse' && tempConnectionStart) {
        stroke(255, 255, 255, 100);
        strokeWeight(2);
        line(tempConnectionStart.x, tempConnectionStart.y, mx, my);
    }

    // Space-hover injection
    if (mode === 'move' && injectModeEnabled && injectKeyHeld) {
        for (let n of neurons) {
            let dx = mx - n.x;
            let dy = my - n.y;
            let dist = Math.sqrt(dx * dx + dy * dy);
            if (dist < injectRadius && !classicIsNode(n)) {
                let distStrength = 1 - dist / injectRadius;  // 1 at center → 0 at edge
                n.voltage += injectStrength * distStrength;
            }
        }
        // Injection Glow with Falloff Blur
        noStroke();
        for (let r = 0; r <= injectRadius; r += 4) {
            // 1 at center, 0 at edge
            let t = r / injectRadius;
            let alpha = lerp(50, 0, t * t);
            fill(56, 189, 248, alpha);
            circle(mx, my, r * 2);
        }
    }
    // Draw Neurons
    for (let n of neurons) {
        n.display();
    }

    // Draw Stimulators
    for (let s of stimulators) {
        s.display();
    }

    // Draw Buttons
    for (let b of buttons) {
        b.display();
    }

    // Draw Outputs
    for (let o of outputs) {
        o.display();
    }

    // Draw Notes
    for (let n of notes) {
        n.display();
    }

    // Draw Probes
    for (let p of probes) {
        p.display();
    }

    // Draw Temp Note Selection
    if (mode === 'note' && noteSelection.length > 0) {
        noFill();
        stroke(255, 204, 0); // Gold
        strokeWeight(2);
        for (let n of noteSelection) {
            circle(n.x, n.y, n.r * 2 + 15);
        }
    }

    // Draw Multi-Selection highlights
    if (multiSelection.length > 0) {
        noFill();
        stroke(56, 189, 248, 180);
        strokeWeight(2);
        drawingContext.setLineDash([6, 4]);
        for (let el of multiSelection) {
            if (el instanceof Neuron) {
                circle(el.x, el.y, el.r * 2 + 12);
            } else if (el instanceof Stimulator || el instanceof OutputDisplay || el instanceof ManualButton) {
                rect(el.x - el.w / 2 - 6, el.y - el.h / 2 - 6, el.w + 12, el.h + 12, 8);
            } else if (el instanceof OscilloscopeProbe) {
                rect(el.x - el.w / 2 - 6, el.y - el.h / 2 - 6, el.w + 12, el.h + 12, 8);
            } else if (el instanceof Note) {
                circle(el.x, el.y, el.w * 2 + 12);
            }
        }
        drawingContext.setLineDash([]);
    }

    // Draw rubber-band selection box
    if (selectionBox) {
        noFill();
        stroke(56, 189, 248, 100);
        strokeWeight(1);
        drawingContext.setLineDash([4, 3]);
        let bx = Math.min(selectionBox.startX, selectionBox.endX);
        let by = Math.min(selectionBox.startY, selectionBox.endY);
        let bw = Math.abs(selectionBox.endX - selectionBox.startX);
        let bh = Math.abs(selectionBox.endY - selectionBox.startY);
        fill(56, 189, 248, 15);
        rect(bx, by, bw, bh);
        drawingContext.setLineDash([]);
    }


    pop();

    if (selectedElement instanceof Synapse) {
        document.getElementById('val-weight').innerText = formatWeight(selectedElement.weight);
    }

    // Update UI Oscilloscope if neuron selected
    updateOscilloscope();

    // Update live RPE readout
    let rpeLiveEl = document.getElementById('rpe-live-value');
    if (rpeLiveEl) rpeLiveEl.innerText = rpeSignal.toFixed(3);
    if (classicRPE) refreshClassicPanel();
}

function drawGrid() {
    stroke(C_GRID);
    strokeWeight(1);
    let gridSize = 40;

    // Grid needs to cover visible area relative to offset and zoom
    let startX = -viewOffset.x / zoomLevel;
    let startY = -viewOffset.y / zoomLevel;
    let endX = startX + width / zoomLevel;
    let endY = startY + height / zoomLevel;

    // Snap to grid
    let gStartX = Math.floor(startX / gridSize) * gridSize;
    let gStartY = Math.floor(startY / gridSize) * gridSize;
    let gEndX = Math.ceil(endX / gridSize) * gridSize;
    let gEndY = Math.ceil(endY / gridSize) * gridSize;

    for (let x = gStartX; x <= gEndX; x += gridSize) line(x, startY, x, endY);
    for (let y = gStartY; y <= gEndY; y += gridSize) line(startX, y, endX, y);
}

function updateSimulation() {
    simTime += 1;

    // 1. Reset input currents
    for (let n of neurons) {
        n.currentInput = 0;
        n.synapticConductance = 0;
    }
    for (let o of outputs) {
        o.currentInput = 0;
    }

    // Update Stimulators
    for (let s of stimulators) {
        s.update();
    }

    // Update Buttons
    for (let b of buttons) {
        b.update();
    }

    // 2. Propagate Synapses FIRST (so currentInput is populated before neurons read it)
    for (let s of synapses) {
        if (classicIsEdge(s)) continue;
        if (s.from instanceof Neuron && s.from.didSpike) s.transmit();
        s.update(); // decay conductance, apply I_syn to target.currentInput
    }

    // 3. Update Neurons (now currentInput has synaptic current from step 2)
    for (let n of neurons) {
        if (!classicIsNode(n)) n.update();
    }

    // 3b. Compute RPE signal from designated DA neuron (cached reference for efficiency)
    if (classicParts()) {
        updateClassicRPE();
    } else if (rpeSourceNeuron) {
        rpeSignal = rpeSourceNeuron.voltage;
    } else {
        rpeSignal = 0;
    }

    // Update each learning rule once, after both spike events and the current RPE are known.
    for (let s of synapses) {
        if (!classicIsEdge(s) && s.from instanceof Neuron && s.to instanceof Neuron && s.plasticityMode !== 'off') s.updatePlasticity();
        if (s.learningFlashTimer > 0) s.learningFlashTimer--;
    }

    // 4. Update Outputs
    for (let o of outputs) {
        o.update();
    }

    // 5. Update Probes
    for (let p of probes) {
        p.update();
    }
}

// === CLASSES ===

class Particle {
    constructor(x, y, target, color) {
        this.x = x;
        this.y = y;
        this.target = target;
        this.color = color;
        this.speed = 1 / 18; // Progress per frame (0-1)
        this.progress = 0;
        this.toRemove = false;
    }

    update(startX, startY, endX, endY, cp) {
        this.progress += this.speed;
        if (this.progress >= 1) {
            this.progress = 1;
            this.toRemove = true;
        }

        if (cp) {
            // Quadratic Bezier: (1-t)^2 * P0 + 2(1-t)t * P1 + t^2 * P2
            let t = this.progress;
            let invT = 1 - t;
            this.x = (invT * invT) * startX + 2 * invT * t * cp.x + (t * t) * endX;
            this.y = (invT * invT) * startY + 2 * invT * t * cp.y + (t * t) * endY;
        } else {
            // Linear Lerp
            this.x = startX + (endX - startX) * this.progress;
            this.y = startY + (endY - startY) * this.progress;
        }
    }

    display() {
        fill(this.color);
        noStroke();
        circle(this.x, this.y, 6);
    }
}

class Stimulator {
    constructor(x, y) {
        this.id = Date.now() + Math.random();
        this.x = x;
        this.y = y;
        this.w = 50;
        this.h = 50;

        // Parameters
        this.type = 'sine'; // constant, sine, pulse, square
        this.amplitude = 1.0;
        this.frequency = 0.05; // Hz approx (cycles per frame? No, needs scaling)
        this.offset = 0.0;
        this.phase = 0.0;

        // Visual State
        this.currentOutput = 0;
        this.isDragging = false;
    }

    update() {
        // time scale: 60 frames = 1 second
        // t = simTime / 60
        let t = simTime;
        let timeSec = t / 60;

        if (this.type === 'constant') {
            this.currentOutput = this.offset + this.amplitude;
        } else if (this.type === 'sine') {
            this.currentOutput = this.offset + this.amplitude * Math.sin(timeSec * this.frequency * TWO_PI + this.phase);
        } else if (this.type === 'square') {
            let val = Math.sin(timeSec * this.frequency * TWO_PI + this.phase);
            this.currentOutput = this.offset + (val >= 0 ? this.amplitude : -this.amplitude);
        } else if (this.type === 'pulse') {
            // Pulse: High for small fraction of period
            let phaseVal = (timeSec * this.frequency + this.phase / TWO_PI) % 1.0;
            if (phaseVal < 0.1) {
                this.currentOutput = this.offset + this.amplitude;
            } else {
                this.currentOutput = this.offset;
            }
        }
    }

    display() {
        // Selection Highlight
        if (selectedElement === this) {
            noFill();
            stroke(C_ACCENT);
            strokeWeight(3);
            rect(this.x - this.w / 2 - 5, this.y - this.h / 2 - 5, this.w + 10, this.h + 10, 5);
        }

        // Draw Box
        fill(30, 41, 59);
        stroke(148, 163, 184);
        strokeWeight(2);
        rect(this.x - this.w / 2, this.y - this.h / 2, this.w, this.h, 5);

        // Draw Icon / Output Visualization
        noStroke();

        // Intensity color based on output
        // Assume range -2 to 2 typically
        let intimacy = map(this.currentOutput, -2, 2, 0, 1);
        let c = lerpColor(color(...C_INH), color(...C_EXC), intimacy);

        // Visual feedback
        fill(c);
        circle(this.x, this.y, 20);

        // Label
        fill(255);
        textSize(10);
        textAlign(CENTER, CENTER);
        noStroke();
        text(this.type.toUpperCase().substring(0, 3), this.x, this.y - 18);

        // Value
        text(this.currentOutput.toFixed(2), this.x, this.y + 18);
    }

    isMouseOver(mx, my) {
        return mx > this.x - this.w / 2 && mx < this.x + this.w / 2 &&
            my > this.y - this.h / 2 && my < this.y + this.h / 2;
    }
}

// === MANUAL BUTTON ===
class ManualButton {
    constructor(x, y) {
        this.id = Date.now() + Math.random();
        this.x = x;
        this.y = y;
        this.w = 44;
        this.h = 44;
        this.voltage = 1.5; // Voltage to send on press
        this.currentOutput = 0;
        this.pressTimer = 0; // Frames remaining in pulse
        this.pulseDuration = 1; // How many frames the pulse lasts
        this.isDragging = false;
    }

    press() {
        this.pressTimer = this.pulseDuration;
    }

    update() {
        if (this.pressTimer > 0) {
            this.currentOutput = this.voltage;
            this.pressTimer--;
        } else {
            this.currentOutput = 0;
        }
    }

    display() {
        let isPressed = this.pressTimer > 0;

        // Selection Highlight
        if (selectedElement === this) {
            noFill();
            stroke(C_ACCENT);
            strokeWeight(3);
            rect(this.x - this.w / 2 - 5, this.y - this.h / 2 - 5, this.w + 10, this.h + 10, 10);
        }

        // Glow when pressed
        if (isPressed) {
            noStroke();
            fill(56, 189, 248, 40);
            circle(this.x, this.y, this.w + 20);
        }

        // Button body
        fill(isPressed ? color(56, 189, 248) : color(30, 41, 59));
        stroke(isPressed ? color(125, 211, 252) : color(148, 163, 184));
        strokeWeight(2);
        rect(this.x - this.w / 2, this.y - this.h / 2, this.w, this.h, 10);

        // Inner circle (button face)
        fill(isPressed ? color(14, 165, 233) : color(51, 65, 85));
        noStroke();
        circle(this.x, this.y, 22);

        // Arrow/bolt icon
        fill(isPressed ? color(255) : color(148, 163, 184));
        textSize(14);
        textAlign(CENTER, CENTER);
        text('⚡', this.x, this.y);

        // Label
        fill(148, 163, 184);
        textSize(8);
        text('BTN', this.x, this.y + this.h / 2 + 10);

        // Voltage label
        if (isPressed) {
            fill(56, 189, 248);
            textSize(9);
            text(this.voltage.toFixed(1) + 'V', this.x, this.y - this.h / 2 - 18);
        }
    }

    isMouseOver(mx, my) {
        return mx > this.x - this.w / 2 && mx < this.x + this.w / 2 &&
            my > this.y - this.h / 2 && my < this.y + this.h / 2;
    }
}


class OutputDisplay {
    constructor(x, y) {
        this.id = Date.now() + Math.random();
        this.x = x;
        this.y = y;
        this.w = 60;
        this.h = 50;

        // Parameters
        this.label = 'Output';
        this.activationThreshold = 0.5;

        // State
        this.currentInput = 0;
        this.isActive = false;
        this.wasActive = false; // Track rising edge
        this.activeGlow = 0; // For smooth glow animation
        this.isDragging = false;

        // Floating text effect
        this.floatingTexts = []; // { yOffset, opacity, text }
        this.maxFloatingTexts = 5;
    }

    update() {
        this.wasActive = this.isActive;
        this.isActive = this.currentInput >= this.activationThreshold;

        // Spawn floating text on rising edge (transition to active)
        if (this.isActive && !this.wasActive) {
            this.spawnFloatingText();
        }

        // Update floating texts
        for (let i = this.floatingTexts.length - 1; i >= 0; i--) {
            let ft = this.floatingTexts[i];
            ft.yOffset -= 0.8; // Float upward
            ft.opacity -= 2.5; // Fade out (~100 frames to fully fade)
            if (ft.opacity <= 0) {
                this.floatingTexts.splice(i, 1);
            }
        }

        // Smooth glow
        let target = this.isActive ? 1.0 : 0.0;
        this.activeGlow += (target - this.activeGlow) * 0.2;
    }

    spawnFloatingText() {
        // If at max, instantly remove the oldest (top-most)
        while (this.floatingTexts.length >= this.maxFloatingTexts) {
            this.floatingTexts.shift(); // Remove oldest
        }

        // Push existing texts up to make room
        for (let ft of this.floatingTexts) {
            ft.yOffset -= 14; // Push up by line height
            // Accelerate fade on older texts when pushed
            ft.opacity = Math.min(ft.opacity, 180);
        }

        // Spawn new text at the top edge of the component
        this.floatingTexts.push({
            yOffset: 0,
            opacity: 255,
            text: this.label
        });
    }

    display() {
        // Selection Highlight
        if (selectedElement === this) {
            noFill();
            stroke(C_ACCENT);
            strokeWeight(3);
            rect(this.x - this.w / 2 - 5, this.y - this.h / 2 - 5, this.w + 10, this.h + 10, 8);
        }

        // Active glow effect
        if (this.activeGlow > 0.05) {
            noStroke();
            let g = this.activeGlow;
            fill(56, 189, 248, g * 60);
            rect(this.x - this.w / 2 - 8, this.y - this.h / 2 - 8, this.w + 16, this.h + 16, 12);
            fill(56, 189, 248, g * 30);
            rect(this.x - this.w / 2 - 14, this.y - this.h / 2 - 14, this.w + 28, this.h + 28, 16);
        }

        // Draw Box — rounded rect with distinct style
        let bgR = lerp(30, 20, this.activeGlow);
        let bgG = lerp(41, 60, this.activeGlow);
        let bgB = lerp(59, 90, this.activeGlow);
        fill(bgR, bgG, bgB);
        stroke(this.isActive ? color(56, 189, 248) : color(148, 163, 184));
        strokeWeight(2);
        rect(this.x - this.w / 2, this.y - this.h / 2, this.w, this.h, 8);

        // Output icon (small monitor/screen shape)
        noFill();
        stroke(this.isActive ? color(56, 189, 248) : color(100, 116, 139));
        strokeWeight(1.5);
        let iconY = this.y - 10;
        rect(this.x - 10, iconY - 6, 20, 12, 2);
        line(this.x - 5, iconY + 6, this.x + 5, iconY + 6);
        line(this.x, iconY + 6, this.x, iconY + 9);
        line(this.x - 6, iconY + 9, this.x + 6, iconY + 9);

        // Label text
        noStroke();
        fill(this.isActive ? 255 : 180);
        textSize(9);
        textAlign(CENTER, CENTER);
        // Truncate label if too long for display
        let displayLabel = this.label.length > 10 ? this.label.substring(0, 9) + '…' : this.label;
        text(displayLabel, this.x, this.y + 14);

        // Input value indicator
        fill(this.isActive ? color(56, 189, 248) : color(100, 116, 139));
        textSize(8);
        text(this.currentInput.toFixed(2), this.x, this.y + 23);

        // Draw floating texts above the component
        textSize(11);
        textAlign(CENTER, CENTER);
        for (let ft of this.floatingTexts) {
            let baseY = this.y - this.h / 2 - 10; // Start above the component
            let drawY = baseY + ft.yOffset;
            let a = Math.max(0, ft.opacity);
            fill(56, 189, 248, a);
            noStroke();
            text(ft.text, this.x, drawY);
        }
    }

    isMouseOver(mx, my) {
        return mx > this.x - this.w / 2 && mx < this.x + this.w / 2 &&
            my > this.y - this.h / 2 && my < this.y + this.h / 2;
    }
}

class Note {
    constructor(x, y, text, targets = []) {
        this.id = Date.now() + Math.random();
        this.x = x;
        this.y = y;
        this.text = text;
        // Store target IDs (accepts both objects with .id and raw IDs)
        this.targetIds = targets.map(t => (typeof t === 'object' && t !== null) ? t.id : t);
        this.minimized = true;
        this.w = 12; // Icon radius
        this.isDragging = false;
    }

    // Resolve targetIds to actual element objects
    getResolvedTargets() {
        let allElements = [...neurons, ...stimulators, ...buttons, ...outputs, ...probes];
        return this.targetIds
            .map(id => allElements.find(el => el.id === id))
            .filter(el => el !== undefined);
    }

    display() {
        // Draw lines to targets
        stroke(255, 255, 255, 50);
        strokeWeight(1);
        drawingContext.setLineDash([5, 5]); // Dashed
        for (let t of this.getResolvedTargets()) {
            line(this.x, this.y, t.x, t.y);
        }
        drawingContext.setLineDash([]); // Reset

        // Selection Highlight
        if (selectedElement === this) {
            noFill();
            stroke(C_ACCENT);
            strokeWeight(3);
            circle(this.x, this.y, this.w * 2 + 5);
        }

        // Icon (Paper)
        fill(255);
        stroke(203, 213, 225); // Slate-300
        strokeWeight(1);
        rect(this.x - 10, this.y - 13, 20, 26, 2);

        // Lines
        stroke(148, 163, 184); // Slate-400
        strokeWeight(2);
        line(this.x - 4, this.y - 4, this.x + 4, this.y - 4);
        line(this.x - 4, this.y + 1, this.x + 4, this.y + 1);
        line(this.x - 4, this.y + 6, this.x + 1, this.y + 6);

        // Expanded Text Box
        if (!this.minimized) {
            let boxW = 200;
            let padding = 10;
            let textW = boxW - padding * 2;

            // Measure text height dynamically
            textSize(12);
            textAlign(LEFT, TOP);
            // Use a hidden draw to measure: p5 text() with width wraps, but
            // we need the bounding box. We can approximate with textLeading and line count.
            let leading = textLeading();
            let words = this.text.split('');
            let testLines = 1;
            let lineW = 0;
            for (let ch of words) {
                if (ch === '\n') { testLines++; lineW = 0; continue; }
                lineW += textWidth(ch);
                if (lineW > textW) { testLines++; lineW = textWidth(ch); }
            }
            let textH = testLines * leading;
            let boxH = textH + padding * 2;

            let boxX = this.x - boxW / 2;
            let boxY = this.y - boxH - 15;

            fill(30, 41, 59, 230); // Panel BG
            stroke(148, 163, 184);
            strokeWeight(1);
            rect(boxX, boxY, boxW, boxH, 8);

            fill(255);
            noStroke();
            textSize(12);
            textAlign(LEFT, TOP);
            text(this.text, boxX + padding, boxY + padding, textW);
        }
    }

    isMouseOver(mx, my) {
        return dist(mx, my, this.x, this.y) < this.w;
    }

    isMouseOverBox(mx, my) {
        if (this.minimized) return false;
        let boxW = 200;
        let padding = 10;
        let textW = boxW - padding * 2;

        // Same height calculation as display()
        textSize(12);
        textAlign(LEFT, TOP);
        let leading = textLeading();
        let chars = this.text.split('');
        let testLines = 1;
        let lineW = 0;
        for (let ch of chars) {
            if (ch === '\n') { testLines++; lineW = 0; continue; }
            lineW += textWidth(ch);
            if (lineW > textW) { testLines++; lineW = textWidth(ch); }
        }
        let textH = testLines * leading;
        let boxH = textH + padding * 2;

        let boxX = this.x - boxW / 2;
        let boxY = this.y - boxH - 15;
        return mx > boxX && mx < boxX + boxW &&
            my > boxY && my < boxY + boxH;
    }

    toggle() {
        this.minimized = !this.minimized;
    }
}

// === OSCILLOSCOPE PROBE ===
class OscilloscopeProbe {
    constructor(x, y, target) {
        this.id = Date.now() + Math.random();
        this.x = x;
        this.y = y;
        this.target = target; // Neuron reference
        this.w = 140;
        this.h = 65;
        this.history = new Array(120).fill(0);
        this.isDragging = false;
    }

    update() {
        if (this.target) {
            let val = this.target.voltage;
            this.history.push(val);
            if (this.history.length > 120) this.history.shift();
        }
    }

    display() {
        let px = this.x;
        let py = this.y;

        // Draw connecting line to target
        if (this.target) {
            stroke(56, 189, 248, 60);
            strokeWeight(1);
            drawingContext.setLineDash([3, 3]);
            line(px, py - this.h / 2, this.target.x, this.target.y);
            drawingContext.setLineDash([]);
        }

        // Panel background
        fill(15, 23, 42, 220);
        stroke(selectedElement === this ? [56, 189, 248] : [51, 65, 85]);
        strokeWeight(selectedElement === this ? 2 : 1);
        rectMode(CENTER);
        rect(px, py, this.w, this.h, 6);
        rectMode(CORNER);

        // Label
        fill(148, 163, 184);
        noStroke();
        textSize(9);
        textAlign(LEFT, TOP);
        let labelX = px - this.w / 2 + 6;
        let labelY = py - this.h / 2 + 4;
        text('PROBE', labelX, labelY);

        // Draw voltage trace
        let traceX = px - this.w / 2 + 6;
        let traceY = py - this.h / 2 + 16;
        let traceW = this.w - 12;
        let traceH = this.h - 22;

        // Trace background
        fill(8, 15, 30);
        noStroke();
        rect(traceX, traceY, traceW, traceH, 2);

        // Grid lines
        stroke(30, 41, 59);
        strokeWeight(0.5);
        for (let i = 0; i < 5; i++) {
            let gy = traceY + (traceH / 4) * i;
            line(traceX, gy, traceX + traceW, gy);
        }

        // Voltage line
        stroke(34, 197, 94);
        strokeWeight(1.5);
        noFill();
        beginShape();

        const V_MIN = -1.0;
        const V_MAX = 1.0;
        const V_RANGE = V_MAX - V_MIN;
        for (let i = 0; i < this.history.length; i++) {
            let x = traceX + (i / (this.history.length - 1)) * traceW;
            let v = constrain(this.history[i], V_MIN, V_MAX);
            let y = traceY + traceH - ((v - V_MIN) / V_RANGE) * traceH;
            vertex(x, y);
        }
        endShape();

        // Threshold line
        if (this.target) {
            let vth = constrain(this.target.thresh, V_MIN, V_MAX);
            let threshY = traceY + traceH - ((vth - V_MIN) / V_RANGE) * traceH;
            stroke(239, 68, 68, 100);
            strokeWeight(0.5);
            drawingContext.setLineDash([3, 2]);
            line(traceX, threshY, traceX + traceW, threshY);
            drawingContext.setLineDash([]);
        }
    }

    isMouseOver(mx, my) {
        return mx > this.x - this.w / 2 && mx < this.x + this.w / 2 &&
            my > this.y - this.h / 2 && my < this.y + this.h / 2;
    }
}


class Neuron {
    constructor(x, y) {
        this.id = Date.now() + Math.random();
        this.x = x;
        this.y = y;
        this.r = 25; // radius

        // Physics Params
        this.voltage = 0; // Voltage
        this.tau = 1; // Decay constant (ms)
        this.thresh = -.50;
        this.bias = -0.7;
        this.refractoryPeriod = 1.5; // ms (frames) — biologically ~1.5ms
        this.refractoryTimer = 0;

        // State
        this.didSpike = false;
        this.spikeTimer = 0; // Visual flash timer

        // Input buffer
        this.currentInput = 0;
        this.synapticConductance = 0;

        // For Graph
        this.history = new Array(100).fill(0);

        this.isDragging = false;

        // Plasticity State (BCM)
        this.avgFiringRate = 0; // Long-term average
        this.theta = 0; // Sliding threshold (avg^2)
    }

    update() {
        // LIF Math: dV = (I - V) / tau * dt
        // Assuming dt = 1 for per-frame update normalization

        let effectiveBias = this.bias;
        if (this.spikeTimer > 0) {
            // Temporary hyperpolarization
            let hyperpolarization = this.bias == 0 ? 0.25 : Math.abs(this.bias * 3.5);
            effectiveBias = this.bias - hyperpolarization;
        }

        if (this.didSpike && this.refractoryTimer === this.refractoryPeriod) {
            this.currentInput += 1; // Depolarization 
        }
        // Leak integration (always)
        let I = effectiveBias + this.currentInput;
        // Semi-implicit conductance term: preserves isolated-neuron integration,
        // but remains stable when many active synapses converge on one neuron.
        let tau = this.tau == 1 ? 1.3 : Math.max(1, this.tau);
        let dV = (I - this.voltage) / (tau + this.synapticConductance);
        this.voltage += dV;

        // Guard against NaN propagation (e.g. from cascading NaN inputs)
        if (isNaN(this.voltage)) this.voltage = 0;

        // didSpike is an event, not a refractory-state flag.
        this.didSpike = false;
        // Refractory logic: block spikes, let voltage decay naturally via tau
        if (this.refractoryTimer > 0) {
            this.refractoryTimer--;
        } else {
            // Spike check
            if (this.voltage >= this.thresh) {
                this.didSpike = true;
                this.voltage += 1.0;
                this.spikeTimer = this.tau + 1;
                this.refractoryTimer = this.refractoryPeriod;
            } else {
                this.didSpike = false;
            }
        }


        // BCM: Update Average Firing Rate
        let instRate = this.didSpike ? 1.0 : 0.0;
        let bcmTau = 1000; // Very slow integration (approx 16s at 60fps)
        this.avgFiringRate += (instRate - this.avgFiringRate) / bcmTau;
        this.theta = this.avgFiringRate * this.avgFiringRate; // avg^2
        // prevent theta from stalling at 0
        if (this.theta < 0.000001) this.theta = 0.000001;

        // Visual Decay
        if (this.spikeTimer > 0) this.spikeTimer--;

        // Record history
        this.history.push(this.voltage);
        if (this.history.length > 100) this.history.shift();
    }

    display() {
        if (classicIsNode(this)) {
            const role = CLASSIC_ROLES.find(r => classicRPE.nodes[r] === this);
            const value = this.voltage;
            const c = role === 'da' ? (value < 0 ? [251,113,133] : value > 0 ? [74,222,128] : [167,139,250]) :
                role === 'reward' ? [251,191,36] : role === 'value' ? [167,139,250] : C_ACCENT;
            if (selectedElement === this) { noFill(); stroke(C_ACCENT); strokeWeight(3); circle(this.x,this.y,this.r*2+10); }
            fill(C_NEURON_BASE); stroke(c); strokeWeight(2); circle(this.x,this.y,this.r*2);
            noStroke(); fill(c); circle(this.x,this.y,Math.max(0,Math.abs(value))*(this.r*2-6));
            fill(240); textAlign(CENTER,CENTER); textSize(13); text(CLASSIC_LABELS[role],this.x,this.y-this.r-14);
            textSize(12); text((value > 0 && role === 'da' ? '+' : '')+value.toFixed(2),this.x,this.y);
            if (role === 'value') { textSize(11); text('w = '+classicRPE.weightEdge.weight.toFixed(3),this.x,this.y+this.r+16); }
            return;
        }
        // Selection Highlight
        if (selectedElement === this) {
            noFill();
            stroke(C_ACCENT);
            strokeWeight(3);
            circle(this.x, this.y, this.r * 2 + 10);
        }

        // DA Neuron Indicator — purple/magenta ring when designated as RPE source
        if (rpeSourceNeuron === this) {
            noFill();
            stroke(180, 80, 220, 160);
            strokeWeight(3);
            drawingContext.setLineDash([4, 3]);
            circle(this.x, this.y, this.r * 2 + 18);
            drawingContext.setLineDash([]);
            // "DA" label
            noStroke();
            fill(180, 80, 220, 200);
            textSize(9);
            textAlign(CENTER, CENTER);
            text('DA', this.x, this.y - this.r - 14);
        }

        // Body
        if (this.spikeTimer > 0) {
            // Decaying flash glow — starts large, shrinks over spikeTimer
            let flashRatio = this.spikeTimer / (this.tau + 1); // 1.0 → 0.0
            let glowSize = this.r * 2 * (1 + 0.6 * flashRatio); // Up to 1.6x neuron size
            let alpha = flashRatio * 255;
            noStroke();
            fill(255, 255, 255, alpha);
            circle(this.x, this.y, glowSize);
            // Normal body on top
            fill(C_SPIKE);
            stroke(C_SPIKE);
        } else {
            // Resting Color (interpolate based on voltage)
            let vNorm = constrain((2 + this.voltage) / (2 + this.thresh), 0, 1);
            let c = color(30 + vNorm * 30, 41 + vNorm * 50, 59 + vNorm * 100);
            fill(c);
            stroke(C_NEURON_STROKE);
        }

        strokeWeight(2);
        circle(this.x, this.y, this.r * 2);

        // Inner Circle (Membrane Potential)
        // Filling outwards
        let vRatio = constrain((2 + this.voltage) / (2 + this.thresh), 0, 1); // Adding 2 ensures proper calc even if both are negative
        if (vRatio > 0.01) {
            noStroke();
            fill(C_ACCENT);
            // Size from 0 to full radius (minus stroke padding)
            let fillR = (this.r * 2 - 4) * Math.sqrt(vRatio); // sqrt for area-relation feel, or linear for radius
            // Linear radius for clearer indication
            fillR = (this.r * 2 - 6) * vRatio;
            circle(this.x, this.y, fillR);
        }
    }

    isMouseOver(mx, my) {
        return dist(mx, my, this.x, this.y) < this.r;
    }
}

let reverseCacheArray = null, reverseCacheLength = -1, reverseCache = new Map();
function hasReverseEdge(from, to) {
    if (reverseCacheArray !== synapses || reverseCacheLength !== synapses.length) {
        reverseCacheArray = synapses;
        reverseCacheLength = synapses.length;
        reverseCache = new Map();
        for (const s of synapses) {
            if (!reverseCache.has(s.from)) reverseCache.set(s.from, new Set());
            reverseCache.get(s.from).add(s.to);
        }
    }
    return reverseCache.get(to)?.has(from) || false;
}

class Synapse {
    constructor(from, to) {
        this.from = from;
        this.to = to;
        this.weight = (from instanceof Stimulator || from instanceof ManualButton) ? 1.0 : 0.5;

        // Neurotransmitter Model
        this.g = 0; // Conductance
        this.gMax = 1.0;
        this.decay = 0.15; // Conductance decay per frame (Reuptake Rate)
        this.sensitivity = 1.0; // Receptor Sensitivity
        this.particles = [];

        // Plasticity State
        this.plasticityMode = 'off'; // 'off', 'stdp', 'bcm', 'stdp-bcm', 'rpe'
        this.plasticityPolarity = 1;
        this.baseLearningRate = 1.0; // Scaler

        // STDP specific
        this.preTrace = 0;
        this.postTrace = 0;
        this.tau_plus = 20;
        this.tau_minus = 20;
        this.A_plus = 1 * 10 ** -8;
        this.A_minus = -1 * 10 ** -8;

        // RPE / Eligibility Trace
        this.eligibilityTrace = 0;    // e_ij — spike-integrated eligibility
        this.rpeTraceMode = 'pre';    // 'pre' or 'pre-post'

        // Visualization of Learning
        this.learningFlashColor = null; // color for spark
        this.learningFlashTimer = 0;
    }
    getReversalPotential() {
        // Excitatory -> 1.0 (pushes high), Inhibitory -> -1.0 (clamps low)
        if (this.weight !== 0) this.plasticityPolarity = Math.sign(this.weight);
        return this.plasticityPolarity;
    }

    getControlPoint() {
        // Check if there is a reverse connection via ID
        let reverseConnected = hasReverseEdge(this.from, this.to);

        if (!reverseConnected) return null;

        let dx = this.to.x - this.from.x;
        let dy = this.to.y - this.from.y;
        let midX = (this.from.x + this.to.x) / 2;
        let midY = (this.from.y + this.to.y) / 2;

        let len = Math.sqrt(dx * dx + dy * dy);
        if (len === 0) return null;

        // Offset vector (perpendicular)
        // (x, y) -> (-y, x) gives 90 deg rotation (Standard 2D normal)
        let ox = -dy / len;
        let oy = dx / len;

        let offset = 80;
        let cp = { x: midX + ox * offset, y: midY + oy * offset };

        return cp;
    }

    transmit() {
        // Spawn Particles
        let count = 1;
        let c = this.weight > 0 ? color(...C_EXC) : color(...C_INH); // Neon Green or Red

        // Make them brighter for particles
        c = lerpColor(c, color(255), 0.5);

        for (let i = 0; i < count; i++) {
            this.particles.push(new Particle(this.from.x, this.from.y, this.to, c));
            // Fixed propagation duration avoids random learning/tuning from visual jitter.
        }
    }

    update() {
        if (this.from instanceof Stimulator || this.from instanceof ManualButton) {
            // Direct Current Injection
            // Synapse acts as a scaler with weight.
            // Basic Input = Output * Weight
            let inputI = this.weight * this.from.currentOutput;
            this.to.currentInput += inputI;
            return;
        }

        // 1. Move Particles
        let cp = this.particles.length ? this.getControlPoint() : null;
        for (let i = this.particles.length - 1; i >= 0; i--) {
            let p = this.particles[i];
            if (p.progress < 0) {
                p.progress += p.speed; // Just waiting
                continue;
            }

            p.update(this.from.x, this.from.y, this.to.x, this.to.y, cp);

            if (p.toRemove) {
                // Increase conductance.
                // Sensitivity scaling with weight magnitude
                this.g += Math.abs(this.weight) * 0.5 * this.sensitivity;
                this.particles.splice(i, 1);
            }
        }

        // 2. Conductance Decay
        this.g *= (1 - this.decay);

        // 3. Apply Current to Target
        if (this.to instanceof OutputDisplay) {
            // OutputDisplay: simple direct injection
            this.to.currentInput += this.g * this.weight;
        } else {
            // Neuron: Conductance Based I = g * (E_rev - V)
            let E_rev = this.getReversalPotential();
            let V = this.to.voltage;
            let I_syn = this.g * (E_rev - V);
            this.to.currentInput += I_syn;
            this.to.synapticConductance += this.g;
        }

        // Plasticity runs once after all neurons and the RPE source have updated.
    }

    updatePlasticity() {
        // Total weight change Δw_ij.
        let weightChange = 0;

        // Trace Decay
        // preTrace ≈ x_j(t): presynaptic trace.
        this.preTrace *= Math.exp(-1 / this.tau_plus);

        // postTrace ≈ y_i(t): postsynaptic trace.
        this.postTrace *= Math.exp(-1 / this.tau_minus);

        if (this.plasticityMode === 'stdp') {
            // Pair-based STDP (Liu et al., 2023)
            // dw_ij/dt = -B_i(t) * y_i(t) δ(t - t_j^f) + B_j x_j(t) δ(t - t_i^f).
            // ~ Change in weight = (-maxPostsynapticWeightChange * preTrace) + (maxPresynapticWeightChange * postTrace)

            // Presynaptic Spike
            if (this.from.didSpike) {

                // Trace increment at pre spike
                this.preTrace += 1.0;

                // Presynaptic Spike after Postsynaptic Spike → LTD
                // Δw_ij(pre) = -B_i * y_i(t)
                // ~ Change in weight = baseLearningRate * (maxPresynapticWeightChange * preTrace)
                weightChange += this.baseLearningRate * (this.A_minus * this.postTrace);
            }

            // Postsynaptic Spike 
            if (this.to.didSpike) {

                // Trace increment at post spike
                this.postTrace += 1.0;

                // Post after Pre → LTP
                // Δw_ij(post) = +B_j * x_j(t)
                // ~ Change in weight = baseLearningRate * (maxPostsynapticWeightChange * postTrace)
                weightChange += this.baseLearningRate * (this.A_plus * this.preTrace);
            }

        } else if (this.plasticityMode === 'bcm') {
            // Bienenstock-Cooper-Munro (BCM) rule
            // dW = learningRate * pre * post * (post - theta)

            // Use traces as "instantaneous" activity rate approximation
            if (this.from.didSpike) this.preTrace += 1.0;
            if (this.to.didSpike) this.postTrace += 1.0;

            weightChange += this.baseLearningRate * this.preTrace * this.postTrace * (this.postTrace - this.to.theta); // base learning rate scales down weight change

        } else if (this.plasticityMode === 'stdp-bcm') {
            // Pair-based STDP with BCM-modulated amplitudes

            let stdp_modulation = 0;
            let bcm_modulation = 0;

            // STDP Calculation
            // Presynaptic Spike
            if (this.from.didSpike) {
                this.preTrace += 1.0;
                stdp_modulation = Math.abs(this.A_minus * this.postTrace);
            }

            // Postsynaptic Spike 
            if (this.to.didSpike) {
                this.postTrace += 1.0;
                stdp_modulation = Math.abs(this.A_plus * this.preTrace);
            }

            // BCM Calculation
            bcm_modulation = this.preTrace * this.postTrace * (this.postTrace - this.to.theta);

            weightChange += this.baseLearningRate * (stdp_modulation * bcm_modulation);

        } else if (this.plasticityMode === 'rpe') {
            // Three-Factor Plasticity: eligibility trace × RPE signal
            // Update eligibility trace every timestep
            let preSpiked = this.from.didSpike ? 1.0 : 0.0;

            if (this.rpeTraceMode === 'pre') {
                // Pre-only: eligible whenever presynaptic neuron fires
                this.eligibilityTrace = this.eligibilityTrace * rpeTraceDecay + preSpiked * rpeTraceEta;
            } else {
                // Pre×Post: only eligible when both pre and post fire close in time
                let postSpiked = this.to.didSpike ? 1.0 : 0.0;
                this.eligibilityTrace = this.eligibilityTrace * rpeTraceDecay + preSpiked * postSpiked * rpeTraceEta;
            }

            // Weight update: Δw = baseLR × λ × δ_RPE × e_ij
            // Only modifies weight when RPE ≠ 0 AND eligibility ≠ 0
            weightChange = this.baseLearningRate * rpeLearningRate * rpeSignal * this.eligibilityTrace;
        }

        // Apply Change
        if (weightChange !== 0) {
            let oldSign = Math.sign(this.weight) || this.plasticityPolarity;
            this.plasticityPolarity=oldSign; // Preserve polarity at zero
            const before = this.weight;
            this.weight += weightChange;

            // Prevent sign flipping
            if (oldSign > 0) {
                this.weight = Math.max(0, Math.min(1, this.weight));
            } else {
                this.weight = Math.max(-1, Math.min(0, this.weight));
            }

            // Visualization
            const appliedChange = this.weight - before;
            if (appliedChange !== 0) {
                this.learningFlashTimer = 10;
                // Green for LTP (positive), Red for LTD (negative)
                this.learningFlashColor = appliedChange > 0 ? [0, 255, 0] : [255, 0, 0];
            }
        }
    }

    display() {
        // Calculate curve control point first
        let cp = this.getControlPoint();

        // Highlight
        if (selectedElement === this) {
            stroke(C_ACCENT);
            strokeWeight(6);
            noFill();
            if (cp) {
                beginShape();
                vertex(this.from.x, this.from.y);
                quadraticVertex(cp.x, cp.y, this.to.x, this.to.y);
                endShape();
            } else {
                line(this.from.x, this.from.y, this.to.x, this.to.y);
            }
        }


        let absW = Math.abs(this.weight);

        // Base Color: Interpolate from dim to bright based on weight magnitude
        let baseC;
        if (this.weight > 0) {
            // Excitatory: Dim Green -> Bright Green
            baseC = lerpColor(color(20, 100, 50), color(...C_EXC), 0.3 + 0.7 * absW);
        } else {
            // Inhibitory: Dim Red -> Bright Red
            baseC = lerpColor(color(100, 20, 20), color(...C_INH), 0.3 + 0.7 * absW);
        }

        // Spike Flash Logic (Reduced now that we have particles)
        // Keep a subtle flash on wire
        let spikeT = this.from.spikeTimer || 0; // Stimulators don't have spikeTimer
        let spikeFactor = constrain(spikeT / 10, 0, 1);
        let finalC = lerpColor(baseC, color(255), spikeFactor * 0.3);

        stroke(finalC);

        let w = absW * 5 + 1;
        strokeWeight(w);

        if (cp) {
            noFill();
            beginShape();
            vertex(this.from.x, this.from.y);
            quadraticVertex(cp.x, cp.y, this.to.x, this.to.y);
            endShape();

            // Direction Arrow
            // Tangent of Quadratic Bezier at t=0.5
            // T(t) = 2(1-t)(P1-P0) + 2t(P2-P1)
            // T(0.5) = (P1-P0) + (P2-P1) = P2 - P0
            // The arrow should point parallel to the line between neurons.

            // Position at t=0.5
            // B(0.5) = 0.25*P0 + 0.5*P1 + 0.25*P2
            let t = 0.5;
            let mx = 0.25 * this.from.x + 0.5 * cp.x + 0.25 * this.to.x;
            let my = 0.25 * this.from.y + 0.5 * cp.y + 0.25 * this.to.y;

            push();
            translate(mx, my);
            // Calculate angle: P2 - P0 (Vector from start to end)
            rotate(atan2(this.to.y - this.from.y, this.to.x - this.from.x));
            fill(finalC);
            stroke(255);
            strokeWeight(2);
            triangle(0, -8, 0, 8, 16, 0);
            pop();

        } else {
            line(this.from.x, this.from.y, this.to.x, this.to.y);

            // Direction Arrow
            push();
            translate((this.from.x + this.to.x) / 2, (this.from.y + this.to.y) / 2);
            rotate(atan2(this.to.y - this.from.y, this.to.x - this.from.x));
            fill(finalC); // Use calculated color
            stroke(255);
            strokeWeight(2);
            triangle(0, -8, 0, 8, 16, 0);
            pop();
        }

        // Learning Flash (Sparks) — drawn AFTER the line so it renders on top
        if (this.learningFlashTimer > 0) {
            let alpha = (this.learningFlashTimer / 10) * 200;
            stroke(this.learningFlashColor[0], this.learningFlashColor[1], this.learningFlashColor[2], alpha);
            strokeWeight(this.learningFlashTimer); // Thicker line
            noFill();
            if (cp) {
                beginShape();
                vertex(this.from.x, this.from.y);
                quadraticVertex(cp.x, cp.y, this.to.x, this.to.y);
                endShape();
            } else {
                line(this.from.x, this.from.y, this.to.x, this.to.y);
            }
        }

        // DRAW PARTICLES
        if (showParticles) {
            for (let p of this.particles) {
                if (p.progress > 0) p.display();
            }
        }

        // Draw Receptor Glow at Target
        if (this.g > 0.1) {
            noStroke();
            fill(this.weight > 0 ? C_EXC : C_INH);
            // Visual feedback of conductance at target
            circle(this.to.x, this.to.y, 5 + this.g * 10);
        }

        // Eligibility Trace Glow (amber haze when synapse is eligible for RPE learning)
        if (this.plasticityMode === 'rpe' && this.eligibilityTrace > 0.01) {
            let eAlpha = Math.min(this.eligibilityTrace, 1.0) * 80;
            stroke(255, 191, 0, eAlpha); // Amber
            strokeWeight(absW * 5 + 4);
            noFill();
            if (cp) {
                beginShape();
                vertex(this.from.x, this.from.y);
                quadraticVertex(cp.x, cp.y, this.to.x, this.to.y);
                endShape();
            } else {
                line(this.from.x, this.from.y, this.to.x, this.to.y);
            }
        }
    }

    isMouseOver(mx, my) {
        let cp = this.getControlPoint();
        if (cp) {
            // Sample Bezier for hit test
            let steps = 15;
            for (let i = 0; i <= steps; i++) {
                let t = i / steps;
                let invT = 1 - t;
                let x = (invT * invT) * this.from.x + 2 * invT * t * cp.x + (t * t) * this.to.x;
                let y = (invT * invT) * this.from.y + 2 * invT * t * cp.y + (t * t) * this.to.y;
                if (dist(mx, my, x, y) < 12) return true;
            }
            return false;
        }

        // Distance to line segment math
        let d = distToSegment(
            { x: mx, y: my },
            { x: this.from.x, y: this.from.y },
            { x: this.to.x, y: this.to.y }
        );
        return d < 10;
    }
}

// === INTERACTION HANDLERS ===

function mousePressed(e) {
    // Ignore clicks on UI elements (only process clicks on the canvas)
    if (e && e.target.tagName !== 'CANVAS') return;
    parameterEdit=null; pointerEdit=captureEdit();
    // Check if clicking on UI
    let ui = document.getElementById('ui-layer');
    let sidebar = document.getElementById('properties-panel');
    let toolbar = document.querySelector('.toolbar');

    // Simple bounding box check vs UI elements logic is handled by CSS pointer-events.
    // But we need to make sure we don't spawn stuff under the UI if possible.
    // For now, rely on pointer-events. If click passes to canvas:

    let w = screenToWorld(mouseX, mouseY);
    let mx = w.x;
    let my = w.y;

    // Check Note
    let clickedNote = null;
    let clickedNoteBox = null;
    let clickedNeuron = null;

    // Check Note Box first (highest priority if visible)
    for (let n of notes) {
        if (n.isMouseOverBox(mx, my)) {
            clickedNoteBox = n;
            break;
        }
    }

    // Check Note Icon
    if (!clickedNoteBox) {
        for (let n of notes) {
            if (n.isMouseOver(mx, my)) {
                clickedNote = n;
                break;
            }
        }
    }

    // 1. Check if clicking an existing neuron

    for (let n of neurons) {
        if (n.isMouseOver(mx, my)) {
            clickedNeuron = n;
            break;
        }
    }

    // 2. Check if clicking a Stimulator
    let clickedStimulator = null;
    if (!clickedNeuron) {
        for (let s of stimulators) {
            if (s.isMouseOver(mx, my)) {
                clickedStimulator = s;
                break;
            }
        }
    }

    // 2a. Check if clicking a Button
    let clickedButton = null;
    if (!clickedNeuron && !clickedStimulator) {
        for (let b of buttons) {
            if (b.isMouseOver(mx, my)) {
                clickedButton = b;
                break;
            }
        }
    }

    // 2b. Check if clicking an Output
    let clickedOutput = null;
    if (!clickedNeuron && !clickedStimulator && !clickedButton) {
        for (let o of outputs) {
            if (o.isMouseOver(mx, my)) {
                clickedOutput = o;
                break;
            }
        }
    }

    // 2c. Check if clicking a Probe
    let clickedProbe = null;
    if (!clickedNeuron && !clickedStimulator && !clickedButton && !clickedOutput) {
        for (let p of probes) {
            if (p.isMouseOver(mx, my)) {
                clickedProbe = p;
                break;
            }
        }
    }

    // 3. Check if clicking a synapse (if no neuron/stimulator/output/note clicked)
    let clickedSynapse = null;
    if (!clickedNeuron && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe && !clickedNote && !clickedNoteBox) {
        for (let s of synapses) {
            if (s.isMouseOver(mx, my)) {
                clickedSynapse = s;
                break;
            }
        }
    }

    // Logic based on Mode
    if (mode === 'neuron') {
        if (!clickedNeuron && !clickedSynapse && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe && !clickedNoteBox) {
            let n = new Neuron(mx, my);
            neurons.push(n);
            selectElement(n);
        }
    } else if (mode === 'stimulator') {
        if (!clickedNeuron && !clickedSynapse && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe && !clickedNoteBox) {
            let s = new Stimulator(mx, my);
            stimulators.push(s);
            selectElement(s);
            setMode('move');
        }
    } else if (mode === 'output') {
        if (!clickedNeuron && !clickedSynapse && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe && !clickedNoteBox) {
            let o = new OutputDisplay(mx, my);
            outputs.push(o);
            selectElement(o);
            setMode('move');
        }
    } else if (mode === 'note') {
        if (clickedNeuron) {
            // Toggle selection
            let idx = noteSelection.indexOf(clickedNeuron);
            if (idx === -1) noteSelection.push(clickedNeuron);
            else noteSelection.splice(idx, 1);
        } else if (!clickedNote && !clickedStimulator && !clickedOutput && !clickedSynapse && !clickedNoteBox) {
            // Clicked empty space -> Create Note
            // Directly create note without prompt
            let n = new Note(mx, my, "New Note", [...noteSelection]); // Copy selection
            n.minimized = false;
            notes.push(n);
            setMode('move');
            noteSelection = [];
            editNote(n);
        }
    } else if (mode === 'probe') {
        // Click a neuron to attach a probe
        if (clickedNeuron) {
            let p = new OscilloscopeProbe(clickedNeuron.x, clickedNeuron.y + 100, clickedNeuron);
            probes.push(p);
            selectElement(p);
            setMode('move');
        }
    } else if (mode === 'button') {
        if (!clickedNeuron && !clickedSynapse && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe && !clickedNoteBox) {
            let b = new ManualButton(mx, my);
            buttons.push(b);
            selectElement(b);
            b.isDragging = true;
            setMode('move');
        }
    } else if (mode === 'gate') {
        // Click empty space to place a logic gate
        if (!clickedNeuron && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe && !clickedNoteBox) {
            spawnLogicGate(gateType, mx, my);
            setMode('move');
        }
    } else if (mode === 'move') {
        let clickedAny = clickedNeuron || clickedStimulator || clickedButton || clickedOutput || clickedProbe || clickedNote;

        // Shift+click: toggle multi-selection
        if (keyIsDown(SHIFT) && clickedAny) {
            let el = clickedNeuron || clickedStimulator || clickedButton || clickedOutput || clickedProbe || clickedNote;
            let idx = multiSelection.indexOf(el);
            if (idx === -1) {
                multiSelection.push(el);
            } else {
                multiSelection.splice(idx, 1);
            }
            selectElement(el);
            return;
        }

        // Shift+drag on empty space: start rubber-band
        if (keyIsDown(SHIFT) && !clickedAny && !clickedNote && !clickedSynapse && !clickedNoteBox) {
            selectionBox = { startX: mx, startY: my, endX: mx, endY: my };
            return;
        }

        if (clickedNoteBox) {
            editNote(clickedNoteBox);
            return;
        } else if (clickedAny) {
            let el = clickedNeuron || clickedStimulator || clickedButton || clickedOutput || clickedProbe || clickedNote;
            // If clicking an element that's in multiSelection, start group drag
            if (multiSelection.includes(el)) {
                isMultiDragging = true;
                multiDragStart = { x: mx, y: my };
                selectElement(el);
            } else {
                // Clear multi-selection, select single element
                multiSelection = [];
                selectElement(el);
                if (el.isDragging !== undefined) el.isDragging = true;
                // Toggle note expand/collapse on single click
                if (el instanceof Note) el.toggle();
            }
        } else if (clickedSynapse) {
            multiSelection = [];
            selectElement(clickedSynapse);
        } else {
            // Start Panning
            isPanning = true;
            lastMouse = { x: mouseX, y: mouseY };
            multiSelection = [];
            selectElement(null); // Deselect
        }
    } else if (mode === 'synapse') {
        if (clickedNeuron) {
            tempConnectionStart = clickedNeuron;
        } else if (clickedStimulator) {
            tempConnectionStart = clickedStimulator;
        } else if (clickedButton) {
            tempConnectionStart = clickedButton;
        }
    } else {
        // Default to allow panning in other modes too if nothing clicked?
        if (!clickedNeuron && !clickedSynapse && !clickedStimulator && !clickedButton && !clickedOutput && !clickedProbe) {
            isPanning = true;
            lastMouse = { x: mouseX, y: mouseY };
        }
    }
}

function mouseDragged(e) {
    if (e && e.target.tagName !== 'CANVAS') return;

    let w = screenToWorld(mouseX, mouseY);
    let mx = w.x;
    let my = w.y;

    if (isPanning) {
        let dx = mouseX - lastMouse.x;
        let dy = mouseY - lastMouse.y;
        viewOffset.x += dx;
        viewOffset.y += dy;
        lastMouse = { x: mouseX, y: mouseY };
        return;
    }

    if (selectionBox) {
        // Update rubber-band
        selectionBox.endX = mx;
        selectionBox.endY = my;
    } else if (isMultiDragging && multiSelection.length > 0) {
        // Group drag
        let ddx = mx - multiDragStart.x;
        let ddy = my - multiDragStart.y;
        for (let el of multiSelection) {
            el.x += ddx;
            el.y += ddy;
        }
        multiDragStart = { x: mx, y: my };
    } else if (mode === 'move' && selectedElement && selectedElement.isDragging) {
        selectedElement.x = mx;
        selectedElement.y = my;
    }
}

function mouseReleased() {
    isPanning = false;

    // End group drag
    isMultiDragging = false;
    multiDragStart = null;

    // Finalize rubber-band selection
    if (selectionBox) {
        let bx1 = Math.min(selectionBox.startX, selectionBox.endX);
        let by1 = Math.min(selectionBox.startY, selectionBox.endY);
        let bx2 = Math.max(selectionBox.startX, selectionBox.endX);
        let by2 = Math.max(selectionBox.startY, selectionBox.endY);
        for (let n of neurons) {
            if (n.x >= bx1 && n.x <= bx2 && n.y >= by1 && n.y <= by2) {
                if (!multiSelection.includes(n)) multiSelection.push(n);
            }
        }
        for (let s of stimulators) {
            if (s.x >= bx1 && s.x <= bx2 && s.y >= by1 && s.y <= by2) {
                if (!multiSelection.includes(s)) multiSelection.push(s);
            }
        }
        for (let o of outputs) {
            if (o.x >= bx1 && o.x <= bx2 && o.y >= by1 && o.y <= by2) {
                if (!multiSelection.includes(o)) multiSelection.push(o);
            }
        }
        for (let p of probes) {
            if (p.x >= bx1 && p.x <= bx2 && p.y >= by1 && p.y <= by2) {
                if (!multiSelection.includes(p)) multiSelection.push(p);
            }
        }
        for (let n of notes) {
            if (n.x >= bx1 && n.x <= bx2 && n.y >= by1 && n.y <= by2) {
                if (!multiSelection.includes(n)) multiSelection.push(n);
            }
        }
        for (let b of buttons) {
            if (b.x >= bx1 && b.x <= bx2 && b.y >= by1 && b.y <= by2) {
                if (!multiSelection.includes(b)) multiSelection.push(b);
            }
        }
        selectionBox = null;
    }

    if (mode === 'move' && selectedElement && selectedElement.isDragging !== undefined) {
        selectedElement.isDragging = false;
    }

    if (mode === 'synapse' && tempConnectionStart) {
        // Find drop target
        let w = screenToWorld(mouseX, mouseY);
        let mx = w.x;
        let my = w.y;

        let target = null;
        for (let n of neurons) {
            if (n.isMouseOver(mx, my) && n !== tempConnectionStart) {
                target = n;
                break;
            }
        }
        // Also check outputs as synapse targets
        if (!target) {
            for (let o of outputs) {
                if (o.isMouseOver(mx, my) && o !== tempConnectionStart) {
                    target = o;
                    break;
                }
            }
        }

        if (target && !classicIsNode(target) && !classicIsNode(tempConnectionStart)) {
            // Check if exists
            let exists = synapses.find(s => s.from === tempConnectionStart && s.to === target);
            if (!exists) {
                let s = new Synapse(tempConnectionStart, target);
                synapses.push(s);
                selectElement(s);
            }
        }
        tempConnectionStart = null;
    }
    commitEdit(pointerEdit); pointerEdit=null;
    refreshRPEPanel();
}

function mouseWheel(e) {
    // Zoom toward cursor
    let zoomFactor = e.delta > 0 ? 0.9 : 1.1; // scroll down = zoom out, scroll up = zoom in
    let newZoom = constrain(zoomLevel * zoomFactor, 0.25, 3.0);

    // Adjust offset so that world point under cursor stays fixed
    // Before zoom: worldX = (mouseX - viewOffset.x) / zoomLevel
    // After zoom:  worldX = (mouseX - newOffset.x) / newZoom
    // Set equal: newOffset.x = mouseX - worldX * newZoom
    let worldX = (mouseX - viewOffset.x) / zoomLevel;
    let worldY = (mouseY - viewOffset.y) / zoomLevel;

    zoomLevel = newZoom;
    viewOffset.x = mouseX - worldX * zoomLevel;
    viewOffset.y = mouseY - worldY * zoomLevel;

    return false; // Prevent page scroll
}

function doubleClicked(e) {
    if (e && e.target.tagName !== 'CANVAS') return;
    let w = screenToWorld(mouseX, mouseY);
    let mx = w.x;
    let my = w.y;

    // Double-click on a ManualButton to fire it
    for (let b of buttons) {
        if (b.isMouseOver(mx, my)) {
            b.press();
            return;
        }
    }
}

// === LOGIC GATES ===
let gateType = 'and'; // 'and', 'or', 'subtract', 'not'

window.setGateType = function (type) {
    gateType = type;
    setMode('gate');
}

function spawnLogicGate(type, x, y) {
    let created = { neurons: [], synapses: [], notes: [] };

    if (type === 'and') {
        // AND Gate: 2 inputs → 1 output, both must fire
        // Net input with both firing ≈ 1.3, one ≈ 0.3
        let inA = new Neuron(x - 80, y - 40);
        let inB = new Neuron(x - 80, y + 40);
        let out = new Neuron(x + 40, y);
        out.thresh = 0.8;
        out.refractoryPeriod = 1;

        neurons.push(inA, inB, out);

        let sA = new Synapse(inA, out);
        sA.weight = 1.0;
        let sB = new Synapse(inB, out);
        sB.weight = 1.0;
        synapses.push(sA, sB);

        // Label note
        let note = new Note(x - 20, y - 70, 'AND Gate', [inA, inB, out]);
        note.minimized = true;
        notes.push(note);

        created = { neurons: [inA, inB, out], synapses: [sA, sB], notes: [note] };

    } else if (type === 'or') {
        // OR Gate: 2 inputs → 1 output, either input fires it
        // Net input with one firing ≈ 0.3
        let inA = new Neuron(x - 80, y - 40);
        let inB = new Neuron(x - 80, y + 40);
        let out = new Neuron(x + 40, y);
        out.thresh = -0.3;
        out.refractoryPeriod = 1;

        neurons.push(inA, inB, out);

        let sA = new Synapse(inA, out);
        sA.weight = 1.0;
        let sB = new Synapse(inB, out);
        sB.weight = 1.0;
        synapses.push(sA, sB);

        let note = new Note(x - 20, y - 70, 'OR Gate', [inA, inB, out]);
        note.minimized = true;
        notes.push(note);

        created = { neurons: [inA, inB, out], synapses: [sA, sB], notes: [note] };

    } else if (type === 'subtract') {
        // SUB Gate: 2 inputs → 1 output, A excites (+1) and B inhibits (-1)
        // A alone gives net ≈ 0.3, A+B cancels out
        let inA = new Neuron(x - 80, y - 40);
        let inB = new Neuron(x - 80, y + 40);
        let out = new Neuron(x + 40, y);
        out.thresh = -0.2;
        out.refractoryPeriod = 1;

        neurons.push(inA, inB, out);

        let sA = new Synapse(inA, out);
        sA.weight = 1.0;   // Excitatory from A
        let sB = new Synapse(inB, out);
        sB.weight = -1.0;  // Inhibitory from B
        synapses.push(sA, sB);

        let note = new Note(x - 20, y - 70, 'SUB Gate', [inA, inB, out]);
        note.minimized = true;
        notes.push(note);

        created = { neurons: [inA, inB, out], synapses: [sA, sB], notes: [note] };

    } else if (type === 'not') {
        // NOT Gate: 1 input → 1 output (output auto-fires, input inhibits)
        let inp = new Neuron(x - 60, y);
        let out = new Neuron(x + 60, y);
        out.bias = 1.5;  // Auto-firing
        out.refractoryPeriod = 3;

        neurons.push(inp, out);

        let s = new Synapse(inp, out);
        s.weight = -1.0;  // Strong inhibition
        synapses.push(s);

        let note = new Note(x, y - 50, 'NOT Gate', [inp, out]);
        note.minimized = true;
        notes.push(note);

        created = { neurons: [inp, out], synapses: [s], notes: [note] };
    }

    // Select the group
    multiSelection = created.neurons;
    if (created.neurons.length > 0) selectElement(created.neurons[created.neurons.length - 1]);

    return created;
}

// === UI LOGIC ===

function setMode(m) {
    if (m === 'note' && mode === 'note' && noteSelection.length > 0) {
        finalizeNote();
        m = 'move';
    }
    mode = m;
    document.querySelectorAll('.toolbar .btn').forEach(b => b.classList.remove('active'));
    document.getElementById('mode-' + m).classList.add('active');
}

let activeNote = null;
let activeNoteOriginalText = null;

function finalizeNote() {
    const before=captureEdit();
    // Calculate centroid
    let cx = 0, cy = 0;
    if (noteSelection.length > 0) {
        for (let n of noteSelection) { cx += n.x; cy += n.y; }
        cx /= noteSelection.length;
        cy /= noteSelection.length;
    } else {
        // Fallback to center of screen (relative to viewOffset)
        // Canvas center is width/2, height/2
        // World coordinates = (Screen - Offset)
        cx = width / 2 - viewOffset.x;
        cy = height / 2 - viewOffset.y;
    }

    let n = new Note(cx, cy, "New Note", [...noteSelection]);
    n.minimized = false; // Start expanded
    notes.push(n);
    noteSelection = [];

    commitEdit(before);
    // Start Editing
    editNote(n);
}

function editNote(note) {
    activeNote = note;
    activeNoteOriginalText=note.text;
    let editor = document.getElementById('note-editor');

    // Position editor over note box
    // Note box is at x - 75, y - 115 (w=150, h=100)
    let boxW = 150;
    let boxH = 100;
    // We need screen coordinates
    // viewOffset is translation. Canvas coordinate (cx, cy) -> Screen (cx + viewOffset.x, cy + viewOffset.y)
    let sx = note.x + viewOffset.x - boxW / 2;
    let sy = note.y + viewOffset.y - boxH - 15;

    editor.style.display = 'block';
    editor.style.left = sx + 'px';
    editor.style.top = sy + 'px';
    editor.value = note.text;

    // Use timeout to ensure it happens after current event loop (prevent immediate blur?)
    setTimeout(() => {
        editor.focus();
    }, 50); // Increased timeout slightly
}

function stopEditingNote(e) {
    if (!activeNote) return;
    let editor = document.getElementById('note-editor');
    activeNote.text = editor.value;
    if(activeNote.text!==activeNoteOriginalText){const note=activeNote, old=activeNoteOriginalText;pushUndo(()=>{note.text=old;});}
    activeNoteOriginalText=null;
    editor.style.display = 'none';
    activeNote = null;
}

// Setup Editor Events
window.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'z' &&
        !textEntry(e.target) && !e.target?.closest?.('#rn-modal,#v1-modal')) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) undoEdit();
    }
}, true);
window.addEventListener('change', () => { parameterEdit=null; });
window.addEventListener('pointerdown', () => { parameterEdit=null; }, true);
window.addEventListener('focusout', () => { parameterEdit=null; });
window.addEventListener('load', () => {
    let editor = document.getElementById('note-editor');
    if (editor) {
        editor.addEventListener('input', () => {
            if (activeNote) activeNote.text = editor.value;
        });
        editor.addEventListener('blur', stopEditingNote);
        editor.addEventListener('keydown', (e) => {
            e.stopPropagation(); // Prevent app shortcuts
        });
        editor.addEventListener('mousedown', (e) => e.stopPropagation()); // Prevent canvas click
    }

    const injectToggle = document.getElementById('inject-toggle');
    const injectStrengthSlider = document.getElementById('inject-strength');

    if (injectToggle) {
        injectToggle.addEventListener('change', (e) => {
            injectModeEnabled = e.target.checked;
        });
    }

    if (injectStrengthSlider) {
        injectStrengthSlider.addEventListener('input', (e) => {
            injectStrength = parseFloat(e.target.value);
        });
    }
});


function keyPressed(e) {
    if (textEntry(e?.target || document.activeElement)) return;
    if (keyCode === ENTER && mode === 'note' && noteSelection.length > 0) {
        finalizeNote();
        setMode('move');
    }
    if (key === 'Delete' || key === 'Backspace') {
        let tag = document.activeElement.tagName;
        if (tag !== 'INPUT' && tag !== 'TEXTAREA') {
            deleteSelected();
        }
    }

    // Copy: Ctrl+C / Cmd+C
    let isMeta = keyIsDown(CONTROL) || (navigator.platform.includes('Mac') && keyIsDown(91));
    if (isMeta && key === 'c') {
        copySelection();
    }
    // Paste: Ctrl+V / Cmd+V
    if (isMeta && key === 'v') {
        pasteSelection();
    }

    if (key === 'a' || keyCode === 65) {
        injectKeyHeld = true;
    }
}

function keyReleased() {
    if (key === 'a' || keyCode === 65) {
        injectKeyHeld = false;
    }
}


function copySelection() {
    let elements = multiSelection.length > 0 ? multiSelection : (selectedElement ? [selectedElement] : []);
    // Filter to only copyable types
    elements = elements.filter(e => e instanceof Neuron || e instanceof Stimulator || e instanceof OutputDisplay);
    if (elements.length === 0) return;

    // Find all synapses between selected elements
    let selectedSet = new Set(elements.map(e => e.id));
    let internalSynapses = synapses.filter(s => selectedSet.has(s.from.id) && selectedSet.has(s.to.id));

    // Compute centroid for relative positioning
    let cx = 0, cy = 0;
    for (let e of elements) { cx += e.x; cy += e.y; }
    cx /= elements.length; cy /= elements.length;

    clipboard = {
        elements: elements.map(e => {
            let base = { id: e.id, x: e.x - cx, y: e.y - cy };
            if (e instanceof Neuron) {
                base.type = 'neuron';
                base.tau = e.tau; base.thresh = e.thresh; base.bias = e.bias;
                base.refractoryPeriod = e.refractoryPeriod;
            } else if (e instanceof Stimulator) {
                base.type = 'stimulator';
                base.stimType = e.type; base.amplitude = e.amplitude;
                base.frequency = e.frequency; base.offset = e.offset; base.phase = e.phase;
            } else if (e instanceof OutputDisplay) {
                base.type = 'output';
                base.label = e.label; base.activationThreshold = e.activationThreshold;
            }
            return base;
        }),
        synapses: internalSynapses.map(s => ({
            fromId: s.from.id, toId: s.to.id, weight: s.weight,
            decay: s.decay, sensitivity: s.sensitivity,
            plasticityMode: s.plasticityMode, baseLearningRate: s.baseLearningRate,
            plasticityPolarity: Math.sign(s.weight)||s.plasticityPolarity, rpeTraceMode: s.rpeTraceMode
        }))
    };
}

function pasteSelection() {
    if (!clipboard) return;
    const before=captureEdit(); parameterEdit=null;

    // Get paste location: center of viewport
    let center = screenToWorld(width / 2, height / 2);

    let idMap = {};
    let newElements = [];

    for (let ed of clipboard.elements) {
        let nx = center.x + ed.x + 40;
        let ny = center.y + ed.y + 40;
        let newEl;
        if (ed.type === 'neuron') {
            newEl = new Neuron(nx, ny);
            newEl.tau = ed.tau; newEl.thresh = ed.thresh; newEl.bias = ed.bias;
            newEl.refractoryPeriod = ed.refractoryPeriod || 1;
            neurons.push(newEl);
        } else if (ed.type === 'stimulator') {
            newEl = new Stimulator(nx, ny);
            newEl.type = ed.stimType; newEl.amplitude = ed.amplitude;
            newEl.frequency = ed.frequency; newEl.offset = ed.offset;
            newEl.phase = ed.phase || 0;
            stimulators.push(newEl);
        } else if (ed.type === 'output') {
            newEl = new OutputDisplay(nx, ny);
            newEl.label = ed.label; newEl.activationThreshold = ed.activationThreshold;
            outputs.push(newEl);
        }
        idMap[ed.id] = newEl;
        newElements.push(newEl);
    }

    for (let sd of clipboard.synapses) {
        let from = idMap[sd.fromId];
        let to = idMap[sd.toId];
        if (from && to) {
            let s = new Synapse(from, to);
            s.weight = sd.weight; s.decay = sd.decay;
            s.sensitivity = sd.sensitivity;
            s.plasticityMode = sd.plasticityMode;
            s.baseLearningRate = sd.baseLearningRate;
            s.plasticityPolarity = Math.sign(s.weight) || sd.plasticityPolarity || 1;
            s.rpeTraceMode = sd.rpeTraceMode || "pre";
            synapses.push(s);
        }
    }

    // Select the new elements
    multiSelection = newElements;
    if (newElements.length === 1) selectElement(newElements[0]);
    commitEdit(before); refreshRPEPanel();
}

function togglePlay() {
    isPlaying = !isPlaying;
    document.getElementById('btn-play').innerText = isPlaying ? "Pause" : "Play";
}

window.toggleInfoPanel = function () {
    let panel = document.getElementById('info-panel');
    if (panel) {
        panel.classList.toggle('hidden');
    }
}

function resetSim() {
    neurons = [];
    stimulators = [];
    buttons = [];
    outputs = [];
    probes = [];
    notes = [];
    synapses = [];
    multiSelection = [];
    // Clear RPE state
    classicRPE = null;
    rpeSourceNeuron = null;
    rpeSourceNeuronId = null;
    rpeSignal = 0;
    refreshRPEPanel();
    selectElement(null);
}

function clearAll() {
    if (confirm("Clear entire circuit?")) {
        resetCircuit();
    }
}

function selectElement(el) {
    selectedElement = el;

    const pNone = document.getElementById('no-selection');
    const pNeuron = document.getElementById('neuron-controls');
    const pSynapse = document.getElementById('synapse-controls');
    const pStimulator = document.getElementById('stimulator-controls');
    const pOutput = document.getElementById('output-controls');
    const pProbe = document.getElementById('probe-controls');
    const pButton = document.getElementById('button-controls');
    const pClassic = document.getElementById('classic-component-controls');
    if (pClassic) pClassic.style.display = 'none';

    pNone.style.display = 'none';
    pNeuron.style.display = 'none';
    pSynapse.style.display = 'none';
    if (pStimulator) pStimulator.style.display = 'none';
    if (pOutput) pOutput.style.display = 'none';
    if (pProbe) pProbe.style.display = 'none';
    if (pButton) pButton.style.display = 'none';

    if (!el) {
        pNone.style.display = 'block';
        return;
    }

    if (classicIsNode(el) || classicIsEdge(el)) {
        if (pClassic) pClassic.style.display = 'block';
        return;
    }
    if (el instanceof Neuron) {
        pNeuron.style.display = 'block';
        // Populate values
        document.getElementById('inp-thresh').value = el.thresh;
        document.getElementById('val-thresh').innerText = el.thresh.toFixed(1);
        document.getElementById('inp-tau').value = el.tau;
        document.getElementById('val-tau').innerText = el.tau;
        document.getElementById('inp-bias').value = el.bias;
        document.getElementById('val-bias').innerText = el.bias.toFixed(2);
        document.getElementById('inp-refractory').value = el.refractoryPeriod;
        document.getElementById('val-refractory').innerText = el.refractoryPeriod;
    } else if (el instanceof Stimulator) {
        if (pStimulator) pStimulator.style.display = 'block';
        document.getElementById('inp-stim-type').value = el.type;
        document.getElementById('inp-stim-amp').value = el.amplitude;
        document.getElementById('val-stim-amp').innerText = el.amplitude.toFixed(2);
        document.getElementById('inp-stim-freq').value = el.frequency;
    } else if (el instanceof ManualButton) {
        if (pButton) pButton.style.display = 'block';
        document.getElementById('inp-btn-voltage').value = el.voltage;
        document.getElementById('val-btn-voltage').innerText = el.voltage.toFixed(2);
        document.getElementById('inp-btn-duration').value = el.pulseDuration;
        document.getElementById('val-btn-duration').innerText = el.pulseDuration;
    } else if (el instanceof Synapse) {
        pSynapse.style.display = 'block';
        document.getElementById('inp-weight').value = el.weight;
        document.getElementById('val-weight').innerText = formatWeight(el.weight);

        // Hide neurotransmitter/plasticity controls for generator or output synapses
        let ntControls = document.getElementById('synapse-neurotransmitter-controls');
        if (el.from instanceof Stimulator || el.from instanceof ManualButton || el.to instanceof OutputDisplay) {
            ntControls.style.display = 'none';
        } else {
            ntControls.style.display = 'block';

            // Receptor Params
            document.getElementById('inp-decay').value = el.decay;
            document.getElementById('val-decay').innerText = el.decay.toFixed(2);

            document.getElementById('inp-sensitivity').value = el.sensitivity;
            document.getElementById('val-sensitivity').innerText = el.sensitivity.toFixed(1);

            // Plasticity Ui
            let pMode = el.plasticityMode || 'off';
            let pLr = el.baseLearningRate !== undefined ? el.baseLearningRate : 1.0;
            // Convert baseLearningRate back to exponent for the slider
            let lrExponent = pLr > 0 ? Math.log10(pLr) : 0;

            document.getElementById('inp-plasticity-mode').value = pMode;
            document.getElementById('plasticity-params').style.display = pMode === 'off' ? 'none' : 'block';
            document.getElementById('inp-lr').value = lrExponent;
            document.getElementById('val-lr').innerText = pLr.toExponential(1);

            // RPE trace mode controls
            let rpeTraceParams = document.getElementById('rpe-trace-params');
            if (rpeTraceParams) {
                rpeTraceParams.style.display = pMode === 'rpe' ? 'block' : 'none';
                if (pMode === 'rpe') {
                    document.getElementById('inp-rpe-trace-mode').value = el.rpeTraceMode || 'pre';
                }
            }
        }
    } else if (el instanceof OutputDisplay) {
        if (pOutput) pOutput.style.display = 'block';
        document.getElementById('inp-out-label').value = el.label;
        document.getElementById('inp-out-thresh').value = el.activationThreshold;
        document.getElementById('val-out-thresh').innerText = el.activationThreshold.toFixed(2);
    } else if (el instanceof OscilloscopeProbe) {
        if (pProbe) pProbe.style.display = 'block';
    }
}

// Expose these globally for HTML access
window.updateNeuronParam = function (param, val) {
    if (selectedElement instanceof Neuron) {
        recordParam(selectedElement,param,parseFloat(val));
        selectedElement[param] = parseFloat(val);
        let displayId = param === 'refractoryPeriod' ? 'val-refractory' : 'val-' + param;
        let formatted = param === 'tau' || param === 'refractoryPeriod' ? selectedElement[param].toFixed(0) : selectedElement[param].toFixed(2);
        document.getElementById(displayId).innerText = formatted;
    }
}

function formatWeight(weight) { return Number(weight).toFixed(8); }

window.updateSynapseParam = function (param, val) {
    if (selectedElement instanceof Synapse) {
        if (param === 'plasticityMode') {
            recordParam(selectedElement,param,val);
            if (selectedElement.plasticityMode !== val) {
                selectedElement.preTrace = selectedElement.postTrace = selectedElement.eligibilityTrace = 0;
            }
            selectedElement.plasticityMode = val;
            document.getElementById('plasticity-params').style.display = val === 'off' ? 'none' : 'block';
            // Show/hide RPE trace mode controls
            let rpeTraceParams = document.getElementById('rpe-trace-params');
            if (rpeTraceParams) {
                rpeTraceParams.style.display = val === 'rpe' ? 'block' : 'none';
            }
            // Show RPE global panel if any synapse uses RPE mode
            refreshRPEPanel();
        } else if (param === 'rpeTraceMode') {
            // String param, don't parseFloat
            recordParam(selectedElement,param,val);
            if (selectedElement.rpeTraceMode !== val) selectedElement.eligibilityTrace=0;
            selectedElement.rpeTraceMode = val;
        } else {
            recordParam(selectedElement,param,parseFloat(val));
            selectedElement[param] = parseFloat(val);
            if (param === 'weight' && selectedElement.weight !== 0) selectedElement.plasticityPolarity = Math.sign(selectedElement.weight);
            // Special formatting
            let decimals = param === "weight" ? 8 : 1;
            if (param === 'decay') decimals = 2;
            let valEl = document.getElementById('val-' + (param === 'baseLearningRate' ? 'lr' : param));
            if (valEl) valEl.innerText = selectedElement[param].toFixed(decimals);
        }
    }
}

window.updateLearningRate = function (exponentVal) {
    if (selectedElement instanceof Synapse) {
        let exponent = parseFloat(exponentVal);
        recordParam(selectedElement,"baseLearningRate",Math.pow(10,exponent));
        selectedElement.baseLearningRate = Math.pow(10, exponent);
        let valEl = document.getElementById('val-lr');
        if (valEl) valEl.innerText = selectedElement.baseLearningRate.toExponential(1);
    }
}

const rpeParams = {
    get learningRate(){return rpeLearningRate;},set learningRate(v){rpeLearningRate=v;},
    get traceDecay(){return rpeTraceDecay;},set traceDecay(v){rpeTraceDecay=v;},
    get traceEta(){return rpeTraceEta;},set traceEta(v){rpeTraceEta=v;}
};
window.updateRPEParam=function(key,value) {
    const val=Number(value);
    recordParam(rpeParams,key,val);
    rpeParams[key]=val;
    const id={learningRate:'lr',traceDecay:'decay',traceEta:'eta'}[key];
    document.getElementById('val-rpe-'+id).innerText=val.toFixed(key==='learningRate'?3:2);
};

// === RPE / DA Source Management ===

// Set the RPE source neuron (called from HTML select)
window.setRPESource = function (idStr) {
    if (classicParts()) return;
    const before=captureEdit();
    if (!idStr || idStr === '') {
        rpeSourceNeuron = null;
        rpeSourceNeuronId = null;
        rpeSignal = 0;
    } else {
        let id = parseFloat(idStr);
        let found = neurons.find(n => n.id === id);
        if (found) {
            rpeSourceNeuron = found;
            rpeSourceNeuronId = found.id;
            rpeSignal = found.voltage;
        } else {
            rpeSourceNeuron = null;
            rpeSourceNeuronId = null; rpeSignal=0;
        }
    }
    commitEdit(before);
}

// Show/hide RPE global panel and populate DA neuron dropdown
// Panel only shows if any synapse currently uses 'rpe' mode
function refreshRPEPanel() {
    refreshClassicPanel();
    let rpePanel = document.getElementById('rpe-global-settings');
    if (!rpePanel) return;

    let hasRPESynapse = !classicParts() && synapses.some(s => s.plasticityMode === 'rpe');
    rpePanel.style.display = hasRPESynapse ? 'block' : 'none';

    if (hasRPESynapse) {
        // Populate DA neuron dropdown with current neurons
        let sel = document.getElementById('inp-rpe-source');
        if (sel) {
            let currentVal = rpeSourceNeuronId;
            sel.innerHTML = '<option value="">None</option>';
            for (let i = 0; i < neurons.length; i++) {
                let n = neurons[i];
                let opt = document.createElement('option');
                opt.value = n.id;
                opt.text = 'Neuron ' + (i + 1);
                if (n.id === currentVal) opt.selected = true;
                sel.appendChild(opt);
            }
        }
        // Sync slider values with current globals
        let lrEl = document.getElementById('inp-rpe-lr');
        if (lrEl) { lrEl.value = rpeLearningRate; document.getElementById('val-rpe-lr').innerText = rpeLearningRate.toFixed(3); }
        let decayEl = document.getElementById('inp-rpe-decay');
        if (decayEl) { decayEl.value = rpeTraceDecay; document.getElementById('val-rpe-decay').innerText = rpeTraceDecay.toFixed(2); }
        let etaEl = document.getElementById('inp-rpe-eta');
        if (etaEl) { etaEl.value = rpeTraceEta; document.getElementById('val-rpe-eta').innerText = rpeTraceEta.toFixed(2); }
    }
}

window.updateStimulatorParam = function (param, val) {
    if (selectedElement instanceof Stimulator) {
        if (param === 'type') {
            recordParam(selectedElement,param,val);
            selectedElement.type = val;
        } else {
            recordParam(selectedElement,param,parseFloat(val));
            selectedElement[param] = parseFloat(val);
            // Map param names to their shortened HTML element ID suffixes
            const paramIdMap = { amplitude: 'amp', frequency: 'freq', offset: 'offset', phase: 'phase' };
            let idSuffix = paramIdMap[param] || param;
            let el = document.getElementById('val-stim-' + idSuffix);
            if (el) el.innerText = selectedElement[param].toFixed(2);
        }
    }
}

window.updateOutputParam = function (param, val) {
    if (selectedElement instanceof OutputDisplay) {
        if (param === 'label') {
            recordParam(selectedElement,param,val);
            selectedElement.label = val;
        } else {
            recordParam(selectedElement,param,parseFloat(val));
            selectedElement[param] = parseFloat(val);
            let el = document.getElementById('val-out-' + (param === 'activationThreshold' ? 'thresh' : param));
            if (el) el.innerText = selectedElement[param].toFixed(2);
        }
    }
}

window.updateButtonParam = function (param, val) {
    if (selectedElement instanceof ManualButton) {
        if (param === 'pulseDuration') {
            recordParam(selectedElement,param,parseInt(val));
            selectedElement.pulseDuration = parseInt(val);
            document.getElementById('val-btn-duration').innerText = val;
        } else {
            recordParam(selectedElement,param,parseFloat(val));
            selectedElement[param] = parseFloat(val);
            let el = document.getElementById('val-btn-' + param);
            if (el) el.innerText = selectedElement[param].toFixed(2);
        }
    }
}

window.deleteSelected = function () {
    const before=captureEdit(); parameterEdit=null;
    // Multi-delete
    let toDelete = multiSelection.length > 0 ? [...multiSelection] : (selectedElement ? [selectedElement] : []);
    for (let el of toDelete) {
        if (el.id !== undefined) for (const note of notes) note.targetIds = note.targetIds.filter(id => id !== el.id);
        if (el instanceof Neuron) {
            synapses = synapses.filter(s => s.from !== el && s.to !== el);
            neurons = neurons.filter(n => n !== el);
            const removedProbes = probes.filter(p => p.target === el);
            probes = probes.filter(p => p.target !== el);
            for (const note of notes) note.targetIds = note.targetIds.filter(id => !removedProbes.some(p => p.id === id));
            for (let note of notes) {
                note.targetIds = note.targetIds.filter(id => id !== el.id);
            }
            // Clear RPE source if this neuron was the DA source
            if (rpeSourceNeuron === el) {
                rpeSourceNeuron = null;
                rpeSourceNeuronId = null;
                rpeSignal = 0;
                refreshRPEPanel();
            }
        } else if (el instanceof Stimulator) {
            synapses = synapses.filter(s => s.from !== el);
            stimulators = stimulators.filter(s => s !== el);
        } else if (el instanceof ManualButton) {
            synapses = synapses.filter(s => s.from !== el);
            buttons = buttons.filter(b => b !== el);
        } else if (el instanceof OutputDisplay) {
            synapses = synapses.filter(s => s.to !== el);
            outputs = outputs.filter(o => o !== el);
        } else if (el instanceof Synapse) {
            synapses = synapses.filter(s => s !== el);
        } else if (el instanceof Note) {
            notes = notes.filter(n => n !== el);
        } else if (el instanceof OscilloscopeProbe) {
            probes = probes.filter(p => p !== el);
        }
    }
    if (classicRPE && !classicParts()) {
        classicRPE = null; rpeSourceNeuron = null; rpeSourceNeuronId = null; rpeSignal = 0;
    }
    multiSelection = [];
    selectElement(null);
    commitEdit(before); refreshRPEPanel();
}

window.updateOscilloscope = function () {
    let container = document.getElementById('oscilloscope');
    container.innerHTML = '';

    if (selectedElement instanceof Neuron) {
        let h = 100;
        let w = container.clientWidth;
        let data = selectedElement.history || [];

        // Choose display range
        const V_MIN = -2.0;
        const V_MAX = 2.0;
        const V_RANGE = V_MAX - V_MIN || 1;

        let pathPoints = data.map((v, i) => {
            let x = (i / Math.max(data.length - 1, 1)) * w;

            // Guard against NaN values in voltage history
            if (isNaN(v)) v = V_MIN;

            // Clamp to range and map V_MIN -> bottom, V_MAX -> top
            let vv = Math.max(V_MIN, Math.min(v, V_MAX));
            let y = h - ((vv - V_MIN) / V_RANGE) * h;

            return `${x},${y}`;
        }).join(' ');

        let ns = "http://www.w3.org/2000/svg";
        let svg = document.createElementNS(ns, "svg");
        svg.setAttribute("width", "100%");
        svg.setAttribute("height", "100%");

        let polyline = document.createElementNS(ns, "polyline");
        polyline.setAttribute("points", pathPoints);
        polyline.setAttribute("class", "graph-line");

        // Threshold Line
        let vth = Math.max(V_MIN, Math.min(V_MAX, selectedElement.thresh));
        let threshY = h - ((vth - V_MIN) / V_RANGE) * h;

        let thresh = document.createElementNS(ns, 'line');
        thresh.setAttribute('x1', 0);
        thresh.setAttribute('y1', threshY);
        thresh.setAttribute('x2', w);
        thresh.setAttribute('y2', threshY);
        thresh.setAttribute('stroke', 'rgba(62, 191, 255, 0.76)');
        thresh.setAttribute('stroke-width', '1');
        thresh.setAttribute('stroke-dasharray', '4,2');  // dashed

        svg.appendChild(polyline);
        svg.appendChild(thresh);
        container.appendChild(svg);
    }
}

// === SAVE / LOAD ===

function serializeCircuit() {
    return {
        neurons: neurons.map(n => ({
            id: n.id, x: n.x, y: n.y, tau: n.tau, thresh: n.thresh, bias: n.bias, refractoryPeriod: n.refractoryPeriod
        })),
        stimulators: stimulators.map(s => ({
            id: s.id, x: s.x, y: s.y, type: s.type, amplitude: s.amplitude, frequency: s.frequency, offset: s.offset, phase: s.phase
        })),
        outputs: outputs.map(o => ({
            id: o.id, x: o.x, y: o.y, label: o.label, activationThreshold: o.activationThreshold
        })),
        synapses: synapses.map(s => ({
            fromId: s.from.id, toId: s.to.id, weight: s.weight,
            decay: s.decay, sensitivity: s.sensitivity,
            plasticityMode: s.plasticityMode, baseLearningRate: s.baseLearningRate,
            rpeTraceMode: s.rpeTraceMode, plasticityPolarity: Math.sign(s.weight)||s.plasticityPolarity
        })),
        probes: probes.map(p => ({
            id: p.id, x: p.x, y: p.y, targetId: p.target ? p.target.id : null
        })),
        buttons: buttons.map(b => ({
            id: b.id, x: b.x, y: b.y, voltage: b.voltage, pulseDuration: b.pulseDuration
        })),
        notes: notes.map(n => ({
            id: n.id, x: n.x, y: n.y, text: n.text, minimized: n.minimized, targetIds: n.targetIds
        })),
        classicRPE: classicSaveData(),
        // RPE global settings
        rpe: {
            sourceNeuronId: rpeSourceNeuronId,
            learningRate: rpeLearningRate,
            traceDecay: rpeTraceDecay,
            traceEta: rpeTraceEta
        }
    };
}
window.saveCircuit = function () {
    const data=serializeCircuit();
    let blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
    let url = URL.createObjectURL(blob);
    let a = document.createElement('a');
    a.href = url;
    a.download = 'circuit.json';
    a.click();
}

function validateCircuit(data) {
    if (!data || !Array.isArray(data.neurons) || !Array.isArray(data.synapses)) throw Error('Missing neurons or synapses');
    const ids=new Set();
    for (const obj of [...data.neurons,...(data.stimulators||[]),...(data.buttons||[]),...(data.outputs||[])]) {
        if (obj.id == null || ids.has(obj.id)) throw Error('Duplicate or missing element ID: '+obj.id);
        ids.add(obj.id);
    }
    for (const edge of data.synapses) if(!ids.has(edge.fromId)||!ids.has(edge.toId)) throw Error('Invalid connection '+edge.fromId+'→'+edge.toId);
    for(const probe of data.probes||[]) if(!data.neurons.some(n=>n.id===probe.targetId)) throw Error('Probe is missing a valid neuron target');
}
window.loadCircuit = function (input) {
    let file = input.files[0];
    if (!file) return;
    let reader = new FileReader();
    reader.onload = function (e) {
        let before=null;
        try {
            let data = JSON.parse(e.target.result);
            validateCircuit(data);
            before=captureEdit(); parameterEdit=null;
            resetSim();

            // Recreate Neurons
            let idMap = {};
            for (let nd of data.neurons) {
                let n = new Neuron(nd.x, nd.y);
                n.id = nd.id;
                n.tau = nd.tau;
                n.thresh = nd.thresh;
                n.bias = nd.bias;
                n.refractoryPeriod = nd.refractoryPeriod !== undefined ? nd.refractoryPeriod : 1.5;
                neurons.push(n);
                idMap[n.id] = n;
            }

            if (data.stimulators) {
                for (let sd of data.stimulators) {
                    let s = new Stimulator(sd.x, sd.y);
                    s.id = sd.id;
                    s.type = sd.type;
                    s.amplitude = sd.amplitude;
                    s.frequency = sd.frequency;
                    s.offset = sd.offset;
                    s.phase = sd.phase || 0;
                    stimulators.push(s);
                    idMap[s.id] = s;
                }
            }

            if (data.outputs) {
                for (let od of data.outputs) {
                    let o = new OutputDisplay(od.x, od.y);
                    o.id = od.id;
                    o.label = od.label || 'Output';
                    o.activationThreshold = od.activationThreshold !== undefined ? od.activationThreshold : 0.5;
                    outputs.push(o);
                    idMap[o.id] = o;
                }
            }

            // Recreate Buttons
            if (data.buttons) {
                for (let bd of data.buttons) {
                    let b = new ManualButton(bd.x, bd.y);
                    b.id = bd.id;
                    b.voltage = bd.voltage !== undefined ? bd.voltage : 1.5;
                    b.pulseDuration = bd.pulseDuration !== undefined ? bd.pulseDuration : 10;
                    buttons.push(b);
                    idMap[b.id] = b;
                }
            }

            // Recreate Synapses
            for (let sd of data.synapses) {
                let fromN = idMap[sd.fromId];
                let toN = idMap[sd.toId];
                if (fromN && toN) {
                    let s = new Synapse(fromN, toN);
                    s.weight = sd.weight;
                    s.plasticityPolarity = Math.sign(s.weight) || sd.plasticityPolarity || 1;
                    if (sd.decay !== undefined) s.decay = sd.decay;
                    if (sd.sensitivity !== undefined) s.sensitivity = sd.sensitivity;
                    if (sd.plasticityMode !== undefined) s.plasticityMode = sd.plasticityMode;
                    if (sd.baseLearningRate !== undefined) s.baseLearningRate = sd.baseLearningRate;
                    if (sd.rpeTraceMode !== undefined) s.rpeTraceMode = sd.rpeTraceMode;
                    synapses.push(s);
                }
            }

            // Recreate Probes
            if (data.probes) {
                for (let pd of data.probes) {
                    let target = idMap[pd.targetId];
                    if (target) {
                        let p = new OscilloscopeProbe(pd.x, pd.y, target);
                        p.id = pd.id;
                        probes.push(p);
                    }
                }
            }

            // Recreate Notes
            if (data.notes) {
                for (let nd of data.notes) {
                    let n = new Note(nd.x, nd.y, nd.text || 'Note', []);
                    n.id = nd.id;
                    n.minimized = nd.minimized !== undefined ? nd.minimized : true;
                    n.targetIds = nd.targetIds || [];
                    notes.push(n);
                }
            }

            // Restore RPE global settings
            if (data.rpe) {
                rpeLearningRate = data.rpe.learningRate !== undefined ? data.rpe.learningRate : 0.01;
                rpeTraceDecay = data.rpe.traceDecay !== undefined ? data.rpe.traceDecay : 0.95;
                rpeTraceEta = data.rpe.traceEta !== undefined ? data.rpe.traceEta : 1.0;
                if (data.rpe.sourceNeuronId !== undefined && data.rpe.sourceNeuronId !== null) {
                    rpeSourceNeuronId = data.rpe.sourceNeuronId;
                    rpeSourceNeuron = neurons.find(n => n.id === rpeSourceNeuronId) || null;
                }
            }
            if (data.classicRPE) loadClassicData(data.classicRPE);
            refreshRPEPanel();
            commitEdit(before);
        } catch (err) {
            if (before) {
                [neurons, stimulators, buttons, outputs, probes, notes, synapses] = before.lists.map(a=>a.slice());
                rpeSourceNeuron=before.source; rpeSourceNeuronId=before.sourceId; classicRPE=before.classic;
                rpeSignal=rpeSourceNeuron ? rpeSourceNeuron.voltage : 0;
                [rpeLearningRate,rpeTraceDecay,rpeTraceEta]=before.globals;
                refreshRPEPanel();
            }
            alert("Error loading circuit: " + err);
        } finally { input.value=''; }
    };
    reader.readAsText(file);
}

// === PRESETS ===
window.loadPreset = function (type) {
    let cx = windowWidth / 2;
    let cy = windowHeight / 2;
    if (type === 'random') {showRandomNetworkModal(cx,cy);return;}
    if (type === 'v1') {showV1Modal(cx,cy);return;}
    const before=captureEdit(); parameterEdit=null;
    resetSim();

    if (type === 'chain') {
        let n1 = new Neuron(cx - 150, cy); n1.bias = -0.7; // pacemaker
        let n2 = new Neuron(cx, cy);
        let n3 = new Neuron(cx + 150, cy);
        neurons.push(n1, n2, n3);
        synapses.push(new Synapse(n1, n2), new Synapse(n2, n3));
    } else if (type === 'oscillator') {
        let n1 = new Neuron(cx - 60, cy); n1.bias = -0.7;
        let n2 = new Neuron(cx + 60, cy); n2.bias = -0.7;
        neurons.push(n1, n2);
        let s1 = new Synapse(n1, n2); s1.weight = 0.8;
        let s2 = new Synapse(n2, n1); s2.weight = 0.8;
        // Kickstart
        n1.voltage = 0.9;
        synapses.push(s1, s2);
    } /*else if (type === 'balanced') {
        // Random network
        for (let i = 0; i < 8; i++) {
            let n = new Neuron(cx + random(-200, 200), cy + random(-200, 200));
            n.bias = -0.9 + random(0.2); // some active
            neurons.push(n);
        }
        for (let i = 0; i < 15; i++) {
            let a = random(neurons);
            let b = random(neurons);
            if (a !== b) {
                let s = new Synapse(a, b);
                s.weight = random() > 0.5 ? 0.8 : -0.8;
                synapses.push(s);
            }
        }
    } */else if (type === 'random') {
        // Show configuration modal
        showRandomNetworkModal(cx, cy);
        return;
    } else if (type === 'v1') {
        showV1Modal(cx, cy);
        return;
    } else if (type === 'rpe') {
        // Event-based cue conditioning. Edges are semantic rate-model
        // connections: only Cue → Value learns; prediction inhibits DA.
        const centerX = cx, centerY = cy;
        const cue = new Neuron(centerX-180, centerY-95);
        const value = new Neuron(centerX-180, centerY+105);
        const reward = new Neuron(centerX+180, centerY-95);
        const da = new Neuron(centerX+180, centerY+105);
        neurons.push(cue,value,reward,da);
        const learn = new Synapse(cue,value); learn.weight=0;
        const inhibit = new Synapse(value,da); inhibit.weight=-1;
        const excite = new Synapse(reward,da); excite.weight=1;
        synapses.push(learn,inhibit,excite);
        configureClassic({cue,value,reward,da},[learn,inhibit,excite]);
        // Reset the viewport so the diagram and panel are visible.
        zoomLevel = Math.min(1,Math.max(.4,(windowWidth-610)/500));
        viewOffset = {x:cx*(1-zoomLevel),y:cy*(1-zoomLevel)};
        selectElement(null);
    }
    commitEdit(before);
}

// === RANDOM NETWORK MODAL ===
function showRandomNetworkModal(cx, cy) {
    // Remove any existing modal
    let existing = document.getElementById('random-network-modal');
    if (existing) existing.remove();

    let overlay = document.createElement('div');
    overlay.id = 'random-network-modal';
    overlay.style.cssText = `
        position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
        background: rgba(0,0,0,0.6); backdrop-filter: blur(4px);
        display: flex; align-items: center; justify-content: center;
        z-index: 10000; font-family: 'Inter', sans-serif;
    `;

    let modal = document.createElement('div');
    modal.style.cssText = `
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px; padding: 32px; width: 360px;
        box-shadow: 0 25px 60px rgba(0,0,0,0.5), 0 0 40px rgba(56,189,248,0.08);
        color: #e2e8f0;
    `;

    modal.innerHTML = `
        <h3 style="margin:0 0 6px 0; font-size:18px; font-weight:600; color:#f1f5f9;">
            🔀 Random Network
        </h3>
        <p style="margin:0 0 20px 0; font-size:13px; color:#94a3b8;">
            Generate a network of randomly connected neurons with random synaptic weights.
        </p>

        <label style="display:block; font-size:13px; color:#cbd5e1; margin-bottom:6px;">
            Number of Neurons
        </label>
        <input type="number" id="rn-neuron-count" value="10" min="2" max="100" style="
            width: 100%; padding: 8px 12px; border-radius: 8px;
            border: 1px solid rgba(148,163,184,0.25); background: #0f172a;
            color: #f1f5f9; font-size: 14px; font-family: 'JetBrains Mono', monospace;
            outline: none; box-sizing: border-box; margin-bottom: 16px;
        ">

        <label style="display:block; font-size:13px; color:#cbd5e1; margin-bottom:6px;">
            Max Connections per Neuron
        </label>
        <input type="number" id="rn-max-conn" value="3" min="1" max="50" style="
            width: 100%; padding: 8px 12px; border-radius: 8px;
            border: 1px solid rgba(148,163,184,0.25); background: #0f172a;
            color: #f1f5f9; font-size: 14px; font-family: 'JetBrains Mono', monospace;
            outline: none; box-sizing: border-box; margin-bottom: 24px;
        ">

        <div style="display:flex; gap:10px; justify-content:flex-end;">
            <button id="rn-cancel" style="
                padding: 8px 18px; border-radius: 8px; border: 1px solid rgba(148,163,184,0.2);
                background: transparent; color: #94a3b8; font-size: 13px; cursor: pointer;
                font-family: 'Inter', sans-serif;
            ">Cancel</button>
            <button id="rn-generate" style="
                padding: 8px 22px; border-radius: 8px; border: none;
                background: linear-gradient(135deg, #38bdf8, #818cf8);
                color: #0f172a; font-size: 13px; font-weight: 600;
                cursor: pointer; font-family: 'Inter', sans-serif;
            ">Generate</button>
        </div>
    `;

    overlay.appendChild(modal);
    document.body.appendChild(overlay);

    // Close on overlay click (outside modal)
    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) overlay.remove();
    });

    // Cancel button
    document.getElementById('rn-cancel').addEventListener('click', () => overlay.remove());

    // Generate button
    document.getElementById('rn-generate').addEventListener('click', () => {
        let neuronCount = parseInt(document.getElementById('rn-neuron-count').value) || 10;
        let maxConn = parseInt(document.getElementById('rn-max-conn').value) || 3;

        // Clamp values
        neuronCount = Math.max(2, Math.min(100, neuronCount));
        maxConn = Math.max(1, Math.min(neuronCount - 1, maxConn));

        overlay.remove();
        generateRandomNetwork(cx, cy, neuronCount, maxConn);
    });

    // Allow Enter key to generate
    modal.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            document.getElementById('rn-generate').click();
        }
        e.stopPropagation(); // Prevent app shortcuts
    });

    // Focus the first input
    setTimeout(() => document.getElementById('rn-neuron-count').focus(), 50);
}

function generateRandomNetwork(cx, cy, neuronCount, maxConn) {
    const before=captureEdit(); parameterEdit=null;
    resetSim();

    // Arrange neurons in a circle
    let radius = Math.max(200, neuronCount * 40); // Scale radius with count
    for (let i = 0; i < neuronCount; i++) {
        let angle = (i / neuronCount) * TWO_PI - HALF_PI; // Start from top
        let nx = cx + Math.cos(angle) * radius;
        let ny = cy + Math.sin(angle) * radius;
        let n = new Neuron(nx, ny);
        neurons.push(n);
    }

    // Track outgoing connection count per neuron
    let outCount = new Array(neuronCount).fill(0);

    // For each neuron, create random outgoing connections up to maxConn
    for (let i = 0; i < neuronCount; i++) {
        // Decide how many connections this neuron gets (1 to maxConn)
        let numConn = Math.floor(random(1, maxConn + 1));

        // Build list of possible targets (all neurons except self)
        let targets = [];
        for (let j = 0; j < neuronCount; j++) {
            if (j !== i) targets.push(j);
        }

        // Shuffle targets and pick up to numConn
        for (let k = targets.length - 1; k > 0; k--) {
            let swap = Math.floor(random(k + 1));
            [targets[k], targets[swap]] = [targets[swap], targets[k]];
        }

        let added = 0;
        for (let t of targets) {
            if (added >= numConn) break;
            if (outCount[i] >= maxConn) break;

            // Check for duplicate synapses
            let duplicate = synapses.some(s => s.from === neurons[i] && s.to === neurons[t]);
            if (duplicate) continue;

            let s = new Synapse(neurons[i], neurons[t]);
            s.plasticityMode = 'stdp-bcm';
            // Random weight: excitatory (positive) or inhibitory (negative)
            // ~65% excitatory, ~35% inhibitory (arbitrary)
            if (random() < 0.65) {
                s.weight = random(0.3, 1.0);  // Excitatory
            } else {
                s.weight = random(-1.0, -0.3); // Inhibitory
            }
            synapses.push(s);
            outCount[i]++;
            added++;
        }
    }

    // Give one random neuron a slight kick to start activity
    neurons[Math.floor(random(neuronCount))].voltage = 0.9;

    // Apply force-directed layout to arrange neurons by topology
    forceDirectedLayout(cx, cy, neurons, synapses);
    commitEdit(before);
}

// === V1 FEATURE DETECTORS PRESET ===

const V1_KERNELS = {
    receptive: {
        label: 'Receptive Field',
        kernel: [
            [0.05, 0.05, 0.05],
            [0.05, 1.0, 0.05],
            [0.05, 0.05, 0.05]
        ]
    },
    vertical: {
        label: 'Vertical Edge ( | )',
        kernel: [
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0]
        ]
    },
    horizontal: {
        label: 'Horizontal Edge ( — )',
        kernel: [
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0]
        ]
    },
    diagonalDown: {
        label: 'Diagonal (↘)',
        kernel: [
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0]
        ]
    },
    diagonalUp: {
        label: 'Diagonal (↗)',
        kernel: [
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0]
        ]
    },
    centerSurround: {
        label: 'Center-Surround',
        kernel: [
            [-0.6, -0.6, -0.6],
            [-0.6, 1.0, -0.6],
            [-0.6, -0.6, -0.6]
        ]
    }
};

function showV1Modal(cx, cy) {
    let existing = document.getElementById('v1-modal');
    if (existing) existing.remove();

    let overlay = document.createElement('div');
    overlay.id = 'v1-modal';
    overlay.style.cssText = `
        position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
        background: rgba(0,0,0,0.6); backdrop-filter: blur(4px);
        display: flex; align-items: center; justify-content: center;
        z-index: 10000; font-family: 'Inter', sans-serif;
    `;

    // Build kernel options HTML
    let optionsHtml = '';
    for (let key in V1_KERNELS) {
        optionsHtml += `<option value="${key}">${V1_KERNELS[key].label}</option>`;
    }

    let modal = document.createElement('div');
    modal.style.cssText = `
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px; padding: 32px; width: 380px;
        box-shadow: 0 25px 60px rgba(0,0,0,0.5), 0 0 40px rgba(56,189,248,0.08);
        color: #e2e8f0;
    `;

    modal.innerHTML = `
        <h3 style="margin:0 0 6px 0; font-size:18px; font-weight:600; color:#f1f5f9;">
            🧠 V1 Feature Detectors
        </h3>
        <p style="margin:0 0 20px 0; font-size:13px; color:#94a3b8;">
            Generate orientation-selective neurons modeled after primary visual cortex (V1) simple cells.
        </p>

        <label style="display:block; font-size:13px; color:#cbd5e1; margin-bottom:6px;">
            Orientation Kernel
        </label>
        <select id="v1-kernel" style="
            width: 100%; padding: 8px 12px; border-radius: 8px;
            border: 1px solid rgba(148,163,184,0.25); background: #0f172a;
            color: #f1f5f9; font-size: 14px; font-family: 'Inter', sans-serif;
            outline: none; box-sizing: border-box; margin-bottom: 16px;
        ">${optionsHtml}</select>

        <div id="v1-kernel-preview" style="
            display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px;
            width: 120px; margin: 0 auto 20px auto;
        "></div>

        <div style="display:flex; gap:10px; justify-content:flex-end;">
            <button id="v1-cancel" style="
                padding: 8px 18px; border-radius: 8px; border: 1px solid rgba(148,163,184,0.2);
                background: transparent; color: #94a3b8; font-size: 13px; cursor: pointer;
                font-family: 'Inter', sans-serif;
            ">Cancel</button>
            <button id="v1-generate" style="
                padding: 8px 22px; border-radius: 8px; border: none;
                background: linear-gradient(135deg, #38bdf8, #818cf8);
                color: #0f172a; font-size: 13px; font-weight: 600;
                cursor: pointer; font-family: 'Inter', sans-serif;
            ">Generate</button>
        </div>
    `;

    overlay.appendChild(modal);
    document.body.appendChild(overlay);

    // Kernel preview update
    function updatePreview() {
        let sel = document.getElementById('v1-kernel').value;
        let k = V1_KERNELS[sel].kernel;
        let preview = document.getElementById('v1-kernel-preview');
        preview.innerHTML = '';
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                let val = k[r][c];
                let cell = document.createElement('div');
                let bg, txt;
                if (val > 0) {
                    let intensity = Math.min(255, Math.round(val * 200));
                    bg = `rgb(34, ${100 + intensity * 0.4}, 94)`;
                    txt = '#fff';
                } else {
                    let intensity = Math.min(255, Math.round(Math.abs(val) * 200));
                    bg = `rgb(${100 + intensity * 0.55}, 34, 34)`;
                    txt = '#fff';
                }
                cell.style.cssText = `
                    width: 36px; height: 36px; border-radius: 6px;
                    display: flex; align-items: center; justify-content: center;
                    font-size: 11px; font-weight: 600; font-family: 'JetBrains Mono', monospace;
                    background: ${bg}; color: ${txt};
                `;
                cell.textContent = val.toFixed(1);
                preview.appendChild(cell);
            }
        }
    }

    document.getElementById('v1-kernel').addEventListener('change', updatePreview);
    updatePreview();

    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) overlay.remove();
    });

    document.getElementById('v1-cancel').addEventListener('click', () => overlay.remove());

    document.getElementById('v1-generate').addEventListener('click', () => {
        let kernelName = document.getElementById('v1-kernel').value;
        overlay.remove();
        generateV1FeatureDetectors(cx, cy, kernelName);
    });

    modal.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') document.getElementById('v1-generate').click();
        e.stopPropagation();
    });
}

function generateV1FeatureDetectors(cx, cy, kernelName) {
    const before=captureEdit(); parameterEdit=null;
    resetSim();

    let kernelDef = V1_KERNELS[kernelName];
    let kernel = kernelDef.kernel;
    let kSize = 3; // 3x3 kernel

    let inputRows = 10, inputCols = 10;
    let featRows = inputRows - kSize + 1; // 8
    let featCols = inputCols - kSize + 1; // 8
    let spacing = 55;
    let gapBetweenGrids = 800;

    // --- Create Input Grid (left) ---
    let inputGrid = [];
    let inputStartX = cx - gapBetweenGrids / 2 - (inputCols - 1) * spacing / 2;
    let inputStartY = cy - (inputRows - 1) * spacing / 2;

    for (let r = 0; r < inputRows; r++) {
        inputGrid[r] = [];
        for (let c = 0; c < inputCols; c++) {
            let n = new Neuron(inputStartX + c * spacing, inputStartY + r * spacing);
            inputGrid[r][c] = n;
            n.voltage=n.bias;
            neurons.push(n);
        }
    }

    // --- Create Feature Map (right, 8×8) ---
    let featGrid = [];
    let featStartX = cx + gapBetweenGrids / 2 - (featCols - 1) * spacing / 2;
    let featStartY = cy - (featRows - 1) * spacing / 2;

    for (let r = 0; r < featRows; r++) {
        featGrid[r] = [];
        for (let c = 0; c < featCols; c++) {
            let n = new Neuron(featStartX + c * spacing, featStartY + r * spacing);
            featGrid[r][c] = n;
            n.voltage=n.bias;
            neurons.push(n);
        }
    }

    // --- Wire Connections using kernel ---
    for (let fr = 0; fr < featRows; fr++) {
        for (let fc = 0; fc < featCols; fc++) {
            let featNeuron = featGrid[fr][fc];

            // Connect to 3x3 patch of input neurons
            for (let kr = 0; kr < kSize; kr++) {
                for (let kc = 0; kc < kSize; kc++) {
                    let ir = fr + kr;
                    let ic = fc + kc;
                    let weight = kernel[kr][kc];

                    let s = new Synapse(inputGrid[ir][ic], featNeuron);
                    s.weight = weight;
                    s.sensitivity = 1.2;
                    if (s.weight < 0.1) s.decay = 0.05; // More influence for inhibitory connections
                    synapses.push(s);
                }
            }
        }
    }

    // --- Add Notes ---
    let inputCenterX = inputStartX + (inputCols - 1) * spacing / 2;
    let featCenterX = featStartX + (featCols - 1) * spacing / 2;
    let noteY = cy - (inputRows - 1) * spacing / 2 - 60;

    let inputNote = new Note(inputCenterX, noteY,
        'Input Grid (10×10)\nRepresents photoreceptor layer', []);
    inputNote.minimized = true;
    notes.push(inputNote);

    let featNote = new Note(featCenterX, noteY,
        'V1 Feature Map (8×8)\n' + kernelDef.label + ' detector\n3×3 kernel convolution', []);
    featNote.minimized = true;
    notes.push(featNote);
    commitEdit(before);
}

// === RECEPTIVE FIELD PRESET ===
function generateReceptiveField(cx, cy) {
    const before=captureEdit(); parameterEdit=null;
    resetSim();

    let inputRows = 10, inputCols = 10;
    // Extra border row/col on each side so edge neurons have falloff targets
    let recRows = inputRows + 2, recCols = inputCols + 2;
    let spacing = 55;
    let gapBetweenGrids = 1000;

    // Gaussian falloff parameters
    let sigma = 1.5;
    let projectionRadius = 3; // max grid distance for connections
    let minWeight = 0.10;     // skip connections weaker than this

    // --- Create Input Grid (left) ---
    let inputGrid = []; // [row][col]
    let inputStartX = cx - gapBetweenGrids / 2 - (inputCols - 1) * spacing / 2;
    let inputStartY = cy - (inputRows - 1) * spacing / 2;

    for (let r = 0; r < inputRows; r++) {
        inputGrid[r] = [];
        for (let c = 0; c < inputCols; c++) {
            let n = new Neuron(inputStartX + c * spacing, inputStartY + r * spacing);
            inputGrid[r][c] = n;
            n.voltage=n.bias;
            neurons.push(n);
        }
    }

    // --- Create Receptive Grid (right, 12×12) ---
    let recGrid = []; // [row][col]
    let recStartX = cx + gapBetweenGrids / 2 - (recCols - 1) * spacing / 2;
    let recStartY = cy - (recRows - 1) * spacing / 2;

    for (let r = 0; r < recRows; r++) {
        recGrid[r] = [];
        for (let c = 0; c < recCols; c++) {
            let n = new Neuron(recStartX + c * spacing, recStartY + r * spacing);
            recGrid[r][c] = n;
            n.voltage=n.bias;
            neurons.push(n);
        }
    }

    // --- Wire Connections ---
    // Each input neuron (ir, ic) maps to receptive neuron (ir+1, ic+1)
    // because the receptive grid has a 1-cell border offset
    for (let ir = 0; ir < inputRows; ir++) {
        for (let ic = 0; ic < inputCols; ic++) {
            let inputNeuron = inputGrid[ir][ic];
            // The corresponding center in the receptive grid (offset by 1)
            let centerR = ir + 1;
            let centerC = ic + 1;

            // Connect to all receptive neurons within projection radius
            for (let dr = -projectionRadius; dr <= projectionRadius; dr++) {
                for (let dc = -projectionRadius; dc <= projectionRadius; dc++) {
                    let tr = centerR + dr;
                    let tc = centerC + dc;

                    // Bounds check
                    if (tr < 0 || tr >= recRows || tc < 0 || tc >= recCols) continue;

                    let dist = Math.sqrt(dr * dr + dc * dc);

                    // Calculate weight: 1.0 at center, Gaussian falloff
                    let weight;
                    if (dr === 0 && dc === 0) {
                        weight = 1.0;
                    } else {
                        weight = Math.exp(-(dist * dist) / (2 * sigma * sigma));
                    }

                    if (weight < minWeight) continue;

                    let s = new Synapse(inputNeuron, recGrid[tr][tc]);
                    s.weight = parseFloat(weight.toFixed(3));
                    synapses.push(s);
                }
            }
        }
    }

    // --- Add Notes ---
    let inputCenterX = inputStartX + (inputCols - 1) * spacing / 2;
    let recCenterX = recStartX + (recCols - 1) * spacing / 2;
    let noteY = cy - (inputRows - 1) * spacing / 2 - 60;

    let inputNote = new Note(inputCenterX, noteY, 'Input Grid (10×10)\nEach neuron projects to its\ncorresponding receptive neuron\nand neighbors with Gaussian falloff', []);
    inputNote.minimized = true;
    notes.push(inputNote);

    let recNote = new Note(recCenterX, noteY, 'Receptive Field (12×12)\nExtra border neurons capture\nedge falloff projections', []);
    recNote.minimized = true;
    notes.push(recNote);
    commitEdit(before);
}

// Fruchterman–Reingold force-directed layout
function forceDirectedLayout(cx, cy, nodeList, edgeList) {
    let n = nodeList.length;
    if (n < 2) return;

    // Layout area proportional to node count
    let area = n * n * 100;
    let initialRadius = 0;
    for (let node of nodeList) {
        initialRadius = Math.max(initialRadius, Math.sqrt(
            (node.x - cx) * (node.x - cx) +
            (node.y - cy) * (node.y - cy)
        ));
    }

    // Keep the ideal edge length at least as large as the initial spread.
    // Otherwise the attractive forces collapse the network toward its center.
    let k = Math.max(Math.sqrt(area / n), initialRadius);

    let iterations = 100;
    let temperature = k * 4; // Initial max displacement
    let coolingRate = temperature / iterations;

    // Working arrays for displacement
    let dx = new Array(n).fill(0);
    let dy = new Array(n).fill(0);

    // Pre-build node → index map for O(1) lookups
    let nodeIndex = new Map();
    for (let i = 0; i < n; i++) nodeIndex.set(nodeList[i], i);

    for (let iter = 0; iter < iterations; iter++) {
        // Reset displacements
        dx.fill(0);
        dy.fill(0);

        // Repulsive forces between all pairs
        for (let i = 0; i < n; i++) {
            for (let j = i + 1; j < n; j++) {
                let diffX = nodeList[i].x - nodeList[j].x;
                let diffY = nodeList[i].y - nodeList[j].y;
                let dist = Math.sqrt(diffX * diffX + diffY * diffY) || 0.01;

                // Repulsive force: k² / dist
                let force = (k * k) / dist;
                let fx = (diffX / dist) * force;
                let fy = (diffY / dist) * force;

                dx[i] += fx;
                dy[i] += fy;
                dx[j] -= fx;
                dy[j] -= fy;
            }
        }

        // Attractive forces along edges
        for (let edge of edgeList) {
            let iFrom = nodeIndex.get(edge.from);
            let iTo = nodeIndex.get(edge.to);
            if (iFrom === undefined || iTo === undefined) continue;

            let diffX = nodeList[iFrom].x - nodeList[iTo].x;
            let diffY = nodeList[iFrom].y - nodeList[iTo].y;
            let dist = Math.sqrt(diffX * diffX + diffY * diffY) || 0.01;

            // Attractive force: dist² / k
            let force = (dist * dist) / k;
            let fx = (diffX / dist) * force;
            let fy = (diffY / dist) * force;

            dx[iFrom] -= fx;
            dy[iFrom] -= fy;
            dx[iTo] += fx;
            dy[iTo] += fy;
        }

        // Apply displacement, clamped by temperature
        for (let i = 0; i < n; i++) {
            let disp = Math.sqrt(dx[i] * dx[i] + dy[i] * dy[i]) || 0.01;
            let scale = Math.min(disp, temperature) / disp;
            nodeList[i].x += dx[i] * scale;
            nodeList[i].y += dy[i] * scale;
        }

        // Cool down
        temperature -= coolingRate;
        if (temperature < 0.1) temperature = 0.1;
    }

    // Re-center around (cx, cy)
    let avgX = 0, avgY = 0;
    for (let node of nodeList) { avgX += node.x; avgY += node.y; }
    avgX /= n;
    avgY /= n;
    for (let node of nodeList) {
        node.x += cx - avgX;
        node.y += cy - avgY;
    }
}

// Math Helper
function sqr(x) { return x * x }
function dist2(v, w) { return sqr(v.x - w.x) + sqr(v.y - w.y) }
function distToSegmentSquared(p, v, w) {
    var l2 = dist2(v, w);
    if (l2 == 0) return dist2(p, v);
    var t = ((p.x - v.x) * (w.x - v.x) + (p.y - v.y) * (w.y - v.y)) / l2;
    t = Math.max(0, Math.min(1, t));
    return dist2(p, {
        x: v.x + t * (w.x - v.x),
        y: v.y + t * (w.y - v.y)
    });
}
function distToSegment(p, v, w) { return Math.sqrt(distToSegmentSquared(p, v, w)); }
