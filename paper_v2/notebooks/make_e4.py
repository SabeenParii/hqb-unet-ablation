"""Builds P1_34_e4_noskip_fast_{A,B}.ipynb from the E3 notebook (P1_28v_e3_vindr_A) of the Paper 1 repository."""
import json, copy, sys
SRC = sys.argv[1]
nb = json.load(open(SRC))
C = [''.join(c['source']) for c in nb['cells']]

PROTO = '''Paper 1 - experiment E4 (bottleneck that the network must use, with a mapping that trains), written before any of these runs was trained.

Motivation: in E3 (VinDr-Mammo, radiologist masks, skip connections) replacing the four-value code changed the Dice by at most 0.004,
so the networks bypassed the slot; in E2 (no skip connections) the code mattered, but E2 used 84 hospital test images, rule-based
masks and five seeds, and its intervals were wide (circuit minus Dense up to 0.036 Dice). With Adam at 1e-4 the angles of the circuit
moved little (W1 weight audit). E4 therefore tests the circuit where the decoder depends on the code and the mapping can train, with
radiologist masks and out-of-fold evaluation of all 596 images, and it adds an entanglement-free control.
Data and folds: exactly as E3 (VinDr-Mammo images with the UEF radiologist breast masks, 596 images of 573 exams, five folds by exam,
fold k test, fold k+1 validation, the other three training; target region: breast without pectoral muscle; 256 x 256).
Architecture: the E3 networks without skip connections (as E2), so all information reaching the decoder passes through the four
values. Mapping (four-to-four slot) learns with an effective learning rate 100 times that of the rest of the network, exactly as W1:
every slot weight is stored as v = w / 100 and used as w = 100 v; initial effective weights equal those of the standard model.
Models (4): HQB-UNet (four-qubit, two-layer circuit, 24 angles, 20 effective), HQB-noent (the same circuit with every CNOT gate removed,
same 24 angles and same initial values; its four outputs are single-qubit functions), HQB-cls (Dense(4, tanh), 20 weights),
HQB-trig (tanh(A cos((pi/2) x + phi)), 20 weights). Seeds 0-4 in every fold: 4 x 5 x 5 = 100 runs.
Matched initialization: all layers a model shares with HQB-UNet (including the circuit angles for HQB-noent) are overwritten with the
initial weights of the standard no-skip HQB-UNet of the same seed and checked in every run; a run stops if the check fails.
Training: exactly as E3 (Adam 1e-4, batch 16, BCE + soft Dice, fp32, Paper 1 augmentation, up to 200 epochs, learning rate halved
after 4 epochs without improvement of the training loss (minimum 1e-7), early stopping on the validation loss from epoch 15 with
patience 10, lowest-validation-loss weights evaluated, threshold 0.5). No hyperparameter is tuned on E4 data. A run whose validation
loss is never finite is recorded as failed and reported; no run is repeated or discarded for its result.
Primary estimands: HQB-UNet - HQB-cls, HQB-UNet - HQB-trig and HQB-UNet - HQB-noent in mean per-image out-of-fold Dice against the
radiologist masks over all 596 images. Uncertainty: crossed hierarchical bootstrap over exams and seeds (10,000 replicates,
numpy default_rng(0)), 95% percentile interval and two-sided bootstrap P, Holm over the three contrasts; resolved if Holm-adjusted
P < 0.05; equivalence within +/-0.01 Dice if the 90% interval lies inside +/-0.01. Every fold and every seed is reported.
Secondary (descriptive): mini-MIAS (322 images, expert masks, women as clusters) and the 84 hospital test images (reader 1), same
contrasts, no fine-tuning, fold models averaged per image and seed; code replacement at test time (constant and swapped codes) to
confirm that the decoder uses the code; change of the slot weights from initialization (angles wrapped to (-pi, pi]); finite-shot
readout of HQB-UNet and HQB-noent (100, 1,000, 10,000 shots); seed-sensitivity checks (independent seed resampling, t interval over
seed-level differences, leave one seed out); comparison with E3 (skip connections, shared rate) is descriptive.
All runs are reported; none is discarded. Weights are deleted after evaluation; probability maps (uint8) are kept.'''

def sub(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a)); return s.replace(a, b)

def make(session):
    out = copy.deepcopy(nb)
    c = list(C)
    c[0] = (f"# P1-34 · Experiment E4: no skip connections, fast-learning four-to-four mapping, entanglement-free control (VinDr-Mammo, 5-fold CV by exam) — session {session}\n"
            "**Runtime: T4 GPU.** Run copies A and B at the same time; they share the 100 runs (4 variants x 5 seeds x 5 folds) through lock files.\n"
            "Resumable: after a disconnect, *Disconnect and delete runtime*, reconnect T4 and **Run all** (finished runs are skipped).\n"
            "Read only: `QSEG_FINAL`, `P1_v2/e3`, `e3_refs`, `mias_ext`, `revision_checks`. Writes only `MyDrive/P1_v2/e4_runs/` and the E4 protocol file.\n"
            "The prespecified text (cell 1) is stored with a UTC time stamp before the first run. Cell 3b is a pre-flight check; it must print PASSED.")
    s = c[1]
    s = sub(s, "SESSION = 'A'", f"SESSION = '{session}'")
    s = sub(s, "RUNS_DIR = f'{OUT}/e3v_runs'", "RUNS_DIR = f'{OUT}/e4_runs'")
    s = sub(s, "LOCAL3 = '/content/e3_local'; TMP = '/content/e3_tmp'", "LOCAL3 = '/content/e3_local'; TMP = '/content/e4_tmp'")
    i, j = s.index('PROTO = """'), s.index('"""', s.index('PROTO = """') + 11) + 3
    s = s[:i] + 'PROTO = """' + PROTO + '"""' + s[j:]
    s = sub(s, "proto = OUT + '/PROTOCOL_e3_vindr_prespecified.txt'", "proto = OUT + '/PROTOCOL_e4_noskip_fast_prespecified.txt'")
    c[1] = s
    # cell 3: add fast slot layers, entanglement-free circuit and matched-initialization builder
    c[3] = c[3].rstrip() + '''

# ---- E4: entanglement-free circuit, fast-learning slot (w = SCALE * v, as W1) and matched initialization
from qseg.quantum_sim import circuit_expvals, tf_ops
SCALE = 100.0
SLOT = ('quantum_circuit', 'classical_replacement', 'trig_replacement')
def _noent(x, w):
    # every CNOT removed: each qubit evolves alone, so <Z_i> depends only on x_i and the angles of qubit i
    return tf.concat([circuit_expvals(x[:, i:i + 1], w[:, i:i + 1, :], tf_ops(), 1) for i in range(4)], axis=1)
class FastCircuit(TFCircuitLayer):
    def build(self, input_shape):
        super().build(input_shape); self.qweights.assign(self.qweights / SCALE)
    def call(self, inputs):
        return circuit_expvals(tf.cast(inputs, tf.float32), SCALE * tf.cast(self.qweights, tf.float32), tf_ops(), self.n_qubits)
class FastCircuitNoEnt(FastCircuit):
    def call(self, inputs):
        return _noent(tf.cast(inputs, tf.float32), SCALE * tf.cast(self.qweights, tf.float32))
class FastDense(layers.Layer):
    def build(self, input_shape):
        self.kernel = self.add_weight(shape=(int(input_shape[-1]), 4), initializer='glorot_uniform', name='kernel')
        self.bias = self.add_weight(shape=(4,), initializer='zeros', name='bias')
        self.kernel.assign(self.kernel / SCALE)
    def call(self, x):
        return tf.tanh(tf.matmul(x, SCALE * self.kernel) + SCALE * self.bias)
class FastTrig(TrigLayer):
    def build(self, input_shape):
        super().build(input_shape); self.A.assign(self.A / SCALE); self.phi.assign(self.phi / SCALE)
    def call(self, x):
        return tf.tanh(tf.matmul(tf.cos(np.pi / 2 * x + SCALE * self.phi), SCALE * self.A, transpose_b=True))

def build_e4(kind, skips=False, filters=(32, 64, 128, 256, 512), dropouts=(0.1, 0.1, 0.2, 0.2, 0.3)):
    """E3 architecture with a fast slot; kind in quantum, noent, classical, trig."""
    inp = layers.Input((256, 256, 1), name='input_image')
    sk, x = [], inp
    for i, (f, d) in enumerate(zip(filters[:-1], dropouts[:-1])):
        x = conv_block(x, f, d, name=f'enc{i + 1}'); sk.append(x)
        x = layers.MaxPooling2D(2, name=f'pool{i + 1}')(x)
    x = conv_block(x, filters[-1], dropouts[-1], name='bottleneck')
    z = layers.Dense(4, activation='tanh', name='pre_dense')(layers.GlobalAveragePooling2D(name='gap')(x))
    _st = random.getstate()      # the slot must not shift later random draws (decoder init, dropout seeds)
    if kind == 'quantum':     z = FastCircuit(4, 2, name='quantum_circuit')(z)
    elif kind == 'noent':     z = FastCircuitNoEnt(4, 2, name='quantum_circuit')(z)
    elif kind == 'trig':      z = FastTrig(name='trig_replacement')(z)
    elif kind == 'classical': z = FastDense(name='classical_replacement')(z)
    else: raise ValueError(kind)
    random.setstate(_st)
    z = CodeSwitch(name='code_switch')(z)
    q = layers.Dense(512, activation='relu', name='post_dense')(z)
    x = layers.Reshape((16, 16, filters[-1]), name='q_reshape')(
        layers.Dense(16 * 16 * filters[-1], activation='relu', name='q_expand')(q))
    for i, (f, s, d) in enumerate(zip(reversed(filters[:-1]), reversed(sk), reversed(dropouts[:-1]))):
        x = layers.UpSampling2D(2, name=f'up{i + 1}')(x)
        if skips: x = layers.Concatenate(name=f'concat{i + 1}')([x, s])
        x = conv_block(x, f, d, name=f'dec{i + 1}')
    return models.Model(inp, output_layer(x), name=f'E4_{kind}')

def build_matched(kind, seed):
    """E4 model; every layer shared with the standard no-skip HQB-UNet of the same seed gets its initial weights.
    For quantum and noent the circuit angles are also copied (divided by SCALE, so the effective angles are identical)."""
    set_seeds(seed); ref = build('quantum', False)
    refw = {l.name: l.get_weights() for l in ref.layers if l.weights}
    set_seeds(seed); m = build_e4(kind, False)
    copied = []
    for l in m.layers:
        if not l.weights or l.name not in refw: continue
        if l.name in SLOT:
            if kind in ('quantum', 'noent'): l.set_weights([w / SCALE for w in refw[l.name]]); copied.append(l.name)
            continue
        l.set_weights(refw[l.name]); copied.append(l.name)
    diff = max(float(np.abs((a * (SCALE if l.name in SLOT else 1)) - b).max())
               for l in m.layers if l.name in copied for a, b in zip(l.get_weights(), refw[l.name]))
    n_shared = int(sum(w.size for l in m.layers if l.name in copied and l.name not in SLOT for w in l.get_weights()))
    sha = hashlib.sha1(b''.join(w.tobytes() for n_ in sorted(refw) for w in refw[n_])).hexdigest()
    del ref; gc.collect(); set_seeds(seed)
    return m, dict(copied=len(copied), init_max_abs_diff=diff, init_shared_params=n_shared, init_sha=sha)

def eff(layer):
    w = np.concatenate([v.numpy().astype(np.float64).ravel() for v in layer.trainable_weights])
    return w * SCALE if layer.name in SLOT else w
AUDIT = SLOT + ('pre_dense', 'post_dense')
'''
    # cell 3b: pre-flight check, inserted after cell 3
    pre = '''# 3b · Pre-flight check (about 2 min; stops if any check fails)
xb = X3[(0, 'train')][0][:2]; yb = X3[(0, 'train')][1][:2]
def one_step(m):
    opt = tf.keras.optimizers.Adam(cfg.learning_rate)
    with tf.GradientTape() as t: loss = bce_dice_loss(yb, m(xb, training=False))
    opt.apply_gradients(zip(t.gradient(loss, m.trainable_weights), m.trainable_weights))
# (1) the entanglement-free circuit equals the full circuit with its CNOT ring removed, and differs from the full circuit
import qseg.quantum_sim as QS
from qseg.quantum_sim import NumpyOps
r_ = np.random.default_rng(0); xs = r_.uniform(-1, 1, (8, 4)); ws = r_.uniform(0, 2 * np.pi, (2, 4, 3))
full = QS.circuit_expvals(xs, ws, NumpyOps(), 4)
_p = QS._ring_perms; QS._ring_perms = lambda n: []
try: noring = QS.circuit_expvals(xs, ws, NumpyOps(), 4)
finally: QS._ring_perms = _p
ne = _noent(tf.constant(xs, tf.float32), tf.constant(ws, tf.float32)).numpy()
print(f'noent vs ring removed {np.abs(ne - noring).max():.1e} | noent vs full {np.abs(ne - full).max():.2f}')
assert np.abs(ne - noring).max() < 1e-5 and np.abs(ne - full).max() > 1e-2, 'entanglement-free circuit check failed'
# (2) matched initialization, identical initial output of quantum (fast) and standard HQB-UNet, slot steps about 100 times larger
for kind, slot in (('quantum', 'quantum_circuit'), ('noent', 'quantum_circuit'), ('classical', 'classical_replacement'), ('trig', 'trig_replacement')):
    tf.keras.backend.clear_session(); set_seeds(1); ms = build({'noent': 'quantum'}.get(kind, kind), False)
    a0 = np.concatenate([v.numpy().ravel() for v in ms.get_layer(slot).trainable_weights]); os_ = ms(xb, training=False).numpy()
    one_step(ms); da = np.abs(np.concatenate([v.numpy().ravel() for v in ms.get_layer(slot).trainable_weights]) - a0).max()
    tf.keras.backend.clear_session(); mf, rec = build_matched(kind, 1); b0 = eff(mf.get_layer(slot)); of = mf(xb, training=False).numpy()
    one_step(mf); db = np.abs(eff(mf.get_layer(slot)) - b0).max()
    out_diff = float(np.abs(os_ - of).max())
    print(f'{kind:9s} init diff {rec["init_max_abs_diff"]:.1e} | output diff {out_diff:.2e} | step ratio {db / max(da, 1e-12):.1f} | copied {rec["copied"]}')
    assert rec['init_max_abs_diff'] < 1e-5 and rec['copied'] > 10 and 30 < db / max(da, 1e-12) < 1000, 'pre-flight check failed'
    if kind == 'quantum': assert out_diff < 1e-4, 'pre-flight check failed (output)'
print('E4 PRE-FLIGHT CHECK PASSED')'''
    # cell 4: runs
    s = c[4]
    s = sub(s, "RUNS = [(f'E3v_f{k}_{m}', KIND[m], k, s) for s in range(5) for k in range(5) for m in ('hq', 'hc', 'ht', 'hf')]",
            "KIND = {'hq': 'quantum', 'h0': 'noent', 'hc': 'classical', 'ht': 'trig'}\n"
            "RUNS = [(f'E4_f{k}_{m}', KIND[m], k, s) for s in range(5) for k in range(5) for m in ('hq', 'h0', 'hc', 'ht')]\nassert len(RUNS) == 100")
    a = s.index("    model = build(kind, True)"); b = s.index("    set_seeds(seed)\n    model.compile")
    s = s[:a] + ("    model, rec = build_matched(kind, seed)\n"
                 "    assert rec['init_max_abs_diff'] < 1e-5 and rec['copied'] > 10, 'matched initialization check failed'\n"
                 "    init_check, n_shared, init_sha = rec['init_max_abs_diff'], rec['init_shared_params'], rec['init_sha']\n"
                 "    w0 = {l.name: eff(l) for l in model.layers if l.name in AUDIT}\n") + s[b:]
    s = sub(s, "    model.load_weights(ck)\n",
            "    model.load_weights(ck)\n"
            "    wc = {}\n"
            "    for l in model.layers:\n"
            "        if l.name in w0:\n"
            "            dd = eff(l) - w0[l.name]\n"
            "            if l.name == 'quantum_circuit': dd = (dd + np.pi) % (2 * np.pi) - np.pi\n"
            "            wc[l.name] = dict(n=int(dd.size), max_abs_change=float(np.abs(dd).max()), rms_change=float(np.sqrt((dd ** 2).mean())))\n"
            "    json.dump(dict(weight_change=wc, slot_scale=SCALE), open(d + '/weight_change.json', 'w'), indent=1)\n")
    s = sub(s, "             session=SESSION, tf_version=tf.__version__)",
            "             slot_max_change=float(max(v['max_abs_change'] for k_, v in wc.items() if k_ in SLOT)),\n"
            "             session=SESSION, tf_version=tf.__version__)")
    s = sub(s, "f\"VinDr {r['test_dice']:.4f} | mini-MIAS {r['mias_dice']:.4f} | CSAW-S {r['csaws_dice']:.4f} | reader1 {r['hospital_reader1']:.4f} | \"",
            "f\"VinDr {r['test_dice']:.4f} | drop {r['test_drop_const']:.3f} | slot change {r['slot_max_change']:.2f} | mini-MIAS {r['mias_dice']:.4f} | \"")
    c[4] = s
    # evaluate(): finite-shot readout also for the entanglement-free circuit
    c[3] = sub(c[3], "    if kind == 'quantum':\n        for n in (100, 1000, 10000):", "    if kind in ('quantum', 'noent'):\n        for n in (100, 1000, 10000):")
    c[5] = sub(c[5], "'test_drop_const', 'test_drop_swapavg', 'epochs_run', 'best_epoch', 'minutes'",
               "'test_drop_const', 'test_drop_swapavg', 'slot_max_change', 'epochs_run', 'best_epoch', 'minutes'")
    cells = []
    for k, src in enumerate(c):
        cell = copy.deepcopy(nb['cells'][k]); cell['source'] = src
        if cell['cell_type'] == 'code': cell['outputs'] = []; cell['execution_count'] = None
        cells.append(cell)
        if k == 3:
            cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=pre))
    out['cells'] = cells
    json.dump(out, open(f'P1_34_e4_noskip_fast_{session}.ipynb', 'w'), indent=1)

for S in ('A', 'B'): make(S)
print('ok')
