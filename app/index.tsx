import React, { useState, useEffect } from 'react';
import {
  View, Text, TextInput, TouchableOpacity, ScrollView,
  StyleSheet, ActivityIndicator, Image,
} from 'react-native';

const ABASYN_LOGO = require('../assets/images/logo.png');
const FLOWER_IMAGES = [
  require('../assets/images/setosa.png'),
  require('../assets/images/versicolor.png'),
  require('../assets/images/virginica.png'),
];

interface Inputs { sl: string; sw: string; pl: string; pw: string; }
interface ModelWeights { W1: number[][]; b1: number[]; W2: number[][]; b2: number[]; W3: number[][]; b3: number[]; }
interface ModelState { model: ModelWeights; accuracy: string; }
interface PredictionResult { probs: number[]; predIdx: number; }
interface Scaler { mean: number[]; std: number[]; }
interface SampleButton { label: string; color: string; data: Inputs; }

const IRIS_X: number[][] = [
  [5.1,3.5,1.4,0.2],[4.9,3.0,1.4,0.2],[4.7,3.2,1.3,0.2],[4.6,3.1,1.5,0.2],
  [5.0,3.6,1.4,0.2],[5.4,3.9,1.7,0.4],[4.6,3.4,1.4,0.3],[5.0,3.4,1.5,0.2],
  [4.4,2.9,1.4,0.2],[4.9,3.1,1.5,0.1],[5.4,3.7,1.5,0.2],[4.8,3.4,1.6,0.2],
  [4.8,3.0,1.4,0.1],[4.3,3.0,1.1,0.1],[5.8,4.0,1.2,0.2],[5.7,4.4,1.5,0.4],
  [5.4,3.9,1.3,0.4],[5.1,3.5,1.4,0.3],[5.7,3.8,1.7,0.3],[5.1,3.8,1.5,0.3],
  [5.4,3.4,1.7,0.2],[5.1,3.7,1.5,0.4],[4.6,3.6,1.0,0.2],[5.1,3.3,1.7,0.5],
  [4.8,3.4,1.9,0.2],[5.0,3.0,1.6,0.2],[5.0,3.4,1.6,0.4],[5.2,3.5,1.5,0.2],
  [5.2,3.4,1.4,0.2],[4.7,3.2,1.6,0.2],[4.8,3.1,1.6,0.2],[5.4,3.4,1.5,0.4],
  [5.2,4.1,1.5,0.1],[5.5,4.2,1.4,0.2],[4.9,3.1,1.5,0.2],[5.0,3.2,1.2,0.2],
  [5.5,3.5,1.3,0.2],[4.9,3.6,1.4,0.1],[4.4,3.0,1.3,0.2],[5.1,3.4,1.5,0.2],
  [5.0,3.5,1.3,0.3],[4.5,2.3,1.3,0.3],[4.4,3.2,1.3,0.2],[5.0,3.5,1.6,0.6],
  [5.1,3.8,1.9,0.4],[4.8,3.0,1.4,0.3],[5.1,3.8,1.6,0.2],[4.6,3.2,1.4,0.2],
  [5.3,3.7,1.5,0.2],[5.0,3.3,1.4,0.2],
  [7.0,3.2,4.7,1.4],[6.4,3.2,4.5,1.5],[6.9,3.1,4.9,1.5],[5.5,2.3,4.0,1.3],
  [6.5,2.8,4.6,1.5],[5.7,2.8,4.5,1.3],[6.3,3.3,4.7,1.6],[4.9,2.4,3.3,1.0],
  [6.6,2.9,4.6,1.3],[5.2,2.7,3.9,1.4],[5.0,2.0,3.5,1.0],[5.9,3.0,4.2,1.5],
  [6.0,2.2,4.0,1.0],[6.1,2.9,4.7,1.4],[5.6,2.9,3.6,1.3],[6.7,3.1,4.4,1.4],
  [5.6,3.0,4.5,1.5],[5.8,2.7,4.1,1.0],[6.2,2.2,4.5,1.5],[5.6,2.5,3.9,1.1],
  [5.9,3.2,4.8,1.8],[6.1,2.8,4.0,1.3],[6.3,2.5,4.9,1.5],[6.1,2.8,4.7,1.2],
  [6.4,2.9,4.3,1.3],[6.6,3.0,4.4,1.4],[6.8,2.8,4.8,1.4],[6.7,3.0,5.0,1.7],
  [6.0,2.9,4.5,1.5],[5.7,2.6,3.5,1.0],[5.5,2.4,3.8,1.1],[5.5,2.4,3.7,1.0],
  [5.8,2.7,3.9,1.2],[6.0,2.7,5.1,1.6],[5.4,3.0,4.5,1.5],[6.0,3.4,4.5,1.6],
  [6.7,3.1,4.7,1.5],[6.3,2.3,4.4,1.3],[5.6,3.0,4.1,1.3],[5.5,2.5,4.0,1.3],
  [5.5,2.6,4.4,1.2],[6.1,3.0,4.6,1.4],[5.8,2.6,4.0,1.2],[5.0,2.3,3.3,1.0],
  [5.6,2.7,4.2,1.3],[5.7,3.0,4.2,1.2],[5.7,2.9,4.2,1.3],[6.2,2.9,4.3,1.3],
  [5.1,2.5,3.0,1.1],[5.7,2.8,4.1,1.3],
  [6.3,3.3,6.0,2.5],[5.8,2.7,5.1,1.9],[7.1,3.0,5.9,2.1],[6.3,2.9,5.6,1.8],
  [6.5,3.0,5.8,2.2],[7.6,3.0,6.6,2.1],[4.9,2.5,4.5,1.7],[7.3,2.9,6.3,1.8],
  [6.7,2.5,5.8,1.8],[7.2,3.6,6.1,2.5],[6.5,3.2,5.1,2.0],[6.4,2.7,5.3,1.9],
  [6.8,3.0,5.5,2.1],[5.7,2.5,5.0,2.0],[5.8,2.8,5.1,2.4],[6.4,3.2,5.3,2.3],
  [6.5,3.0,5.5,1.8],[7.7,3.8,6.7,2.2],[7.7,2.6,6.9,2.3],[6.0,2.2,5.0,1.5],
  [6.9,3.2,5.7,2.3],[5.6,2.8,4.9,2.0],[7.7,2.8,6.7,2.0],[6.3,2.7,4.9,1.8],
  [6.7,3.3,5.7,2.1],[7.2,3.2,6.0,1.8],[6.2,2.8,4.8,1.8],[6.1,3.0,4.9,1.8],
  [6.4,2.8,5.6,2.1],[7.2,3.0,5.8,1.6],[7.4,2.8,6.1,1.9],[7.9,3.8,6.4,2.0],
  [6.4,2.8,5.6,2.2],[6.3,2.8,5.1,1.5],[6.1,2.6,5.6,1.4],[7.7,3.0,6.1,2.3],
  [6.3,3.4,5.6,2.4],[6.4,3.1,5.5,1.8],[6.0,3.0,4.8,1.8],[6.9,3.1,5.4,2.1],
  [6.7,3.1,5.6,2.4],[6.9,3.1,5.1,2.3],[5.8,2.7,5.1,1.9],[6.8,3.2,5.9,2.3],
  [6.7,3.3,5.7,2.5],[6.7,3.0,5.2,2.3],[6.3,2.5,5.0,1.9],[6.5,3.0,5.2,2.0],
  [6.2,3.4,5.4,2.3],[5.9,3.0,5.1,1.8],
];
const IRIS_Y: number[] = [...Array(50).fill(0), ...Array(50).fill(1), ...Array(50).fill(2)];
const CLASS_NAMES = ['Iris Setosa', 'Iris Versicolor', 'Iris Virginica'];
const CLASS_COLORS = ['#00e5a0', '#ffd166', '#ef476f'];

const SAMPLE_BUTTONS: SampleButton[] = [
  { label: '🌸 Setosa', color: '#00e5a0', data: { sl: '5.1', sw: '3.5', pl: '1.4', pw: '0.2' } },
  { label: '🌼 Versicolor', color: '#ffd166', data: { sl: '6.0', sw: '2.9', pl: '4.5', pw: '1.5' } },
  { label: '🌺 Virginica', color: '#ef476f', data: { sl: '6.5', sw: '3.0', pl: '5.8', pw: '2.2' } },
];

function relu(x: number) { return Math.max(0, x); }
function softmax(arr: number[]) {
  const mx = Math.max(...arr), e = arr.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
function matVec(W: number[][], b: number[], x: number[]) {
  return b.map((bv, i) => W[i].reduce((acc, w, j) => acc + w * x[j], 0) + bv);
}
function applyRelu(v: number[]) { return v.map(relu); }

function computeScaler(X: number[][]) {
  const n = X.length, d = X[0].length;
  const mean: number[] = Array(d).fill(0);
  X.forEach(row => row.forEach((v, j) => (mean[j] += v)));
  mean.forEach((_, j) => (mean[j] /= n));
  const std: number[] = Array(d).fill(0);
  X.forEach(row => row.forEach((v, j) => (std[j] += (v - mean[j]) ** 2)));
  std.forEach((_, j) => (std[j] = Math.sqrt(std[j] / n)));
  return { mean, std };
}
const SCALER = computeScaler(IRIS_X);
function scale(x: number[]) { return x.map((v, j) => (v - SCALER.mean[j]) / (SCALER.std[j] || 1)); }

function randn() {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function initWeights(inDim: number, outDim: number) {
  return Array.from({ length: outDim }, () =>
    Array.from({ length: inDim }, () => randn() * Math.sqrt(2 / inDim)));
}

function trainModel(X_scaled: number[][], y: number[]): ModelWeights {
  let W1 = initWeights(4, 8), b1: number[] = Array(8).fill(0);
  let W2 = initWeights(8, 16), b2: number[] = Array(16).fill(0);
  let W3 = initWeights(16, 3), b3: number[] = Array(3).fill(0);
  const lr = 0.01, epochs = 300;
  for (let ep = 0; ep < epochs; ep++) {
    const idx = [...Array(X_scaled.length).keys()].sort(() => Math.random() - 0.5);
    for (const i of idx) {
      const x = X_scaled[i], label = y[i];
      const z1 = applyRelu(matVec(W1, b1, x));
      const z2 = applyRelu(matVec(W2, b2, z1));
      const z3 = matVec(W3, b3, z2);
      const p = softmax(z3);
      const t = [0, 0, 0]; t[label] = 1;
      const d3 = p.map((pv, k) => pv - t[k]);
      for (let k = 0; k < 3; k++) { b3[k] -= lr * clip(d3[k]); for (let j = 0; j < 16; j++) W3[k][j] -= lr * clip(d3[k]) * z2[j]; }
      const d2raw = Array(16).fill(0);
      for (let j = 0; j < 16; j++) for (let k = 0; k < 3; k++) d2raw[j] += W3[k][j] * d3[k];
      const d2 = d2raw.map((v, j) => v * (z2[j] > 0 ? 1 : 0));
      for (let j = 0; j < 16; j++) { b2[j] -= lr * clip(d2[j]); for (let m = 0; m < 8; m++) W2[j][m] -= lr * clip(d2[j]) * z1[m]; }
      const d1raw = Array(8).fill(0);
      for (let m = 0; m < 8; m++) for (let j = 0; j < 16; j++) d1raw[m] += W2[j][m] * d2[j];
      const d1 = d1raw.map((v, m) => v * (z1[m] > 0 ? 1 : 0));
      for (let m = 0; m < 8; m++) { b1[m] -= lr * clip(d1[m]); for (let n = 0; n < 4; n++) W1[m][n] -= lr * clip(d1[m]) * x[n]; }
    }
  }
  return { W1, b1, W2, b2, W3, b3 };
}

function clip(v: number) { return Math.max(-5, Math.min(5, v)); }

function predict(model: ModelWeights, x_raw: number[]) {
  const x = scale(x_raw), { W1, b1, W2, b2, W3, b3 } = model;
  const z1 = applyRelu(matVec(W1, b1, x));
  const z2 = applyRelu(matVec(W2, b2, z1));
  const probs = softmax(matVec(W3, b3, z2));
  if (probs.some(isNaN)) return [1/3, 1/3, 1/3];
  return probs;
}

function evalAccuracy(model: ModelWeights, X_scaled: number[][], y: number[]) {
  let correct = 0;
  for (let i = 0; i < X_scaled.length; i++) {
    const { W1, b1, W2, b2, W3, b3 } = model;
    const z1 = applyRelu(matVec(W1, b1, X_scaled[i]));
    const z2 = applyRelu(matVec(W2, b2, z1));
    const p = softmax(matVec(W3, b3, z2));
    if (p.indexOf(Math.max(...p)) === y[i]) correct++;
  }
  return (correct / X_scaled.length * 100).toFixed(1);
}

export default function App(): React.JSX.Element {
  const [isLoading, setIsLoading] = useState(true);
  const [inputs, setInputs] = useState<Inputs>({ sl: '', sw: '', pl: '', pw: '' });
  const [result, setResult] = useState<{ probs: number[]; predIdx: number } | null>(null);
  const [modelState, setModelState] = useState<ModelState | null>(null);
  const [training, setTraining] = useState(false);
  const [error, setError] = useState('');
  const [activeSample, setActiveSample] = useState<number | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => setIsLoading(false), 2000);
    return () => clearTimeout(timer);
  }, []);

  if (isLoading) {
    return (
      <View style={styles.splashContainer}>
        <Image source={ABASYN_LOGO} style={styles.splashLogo} resizeMode="contain" />
      </View>
    );
  }

  const handleTrain = () => {
    setTraining(true); setResult(null);
    setTimeout(() => {
      const X_scaled = IRIS_X.map(scale);
      const model = trainModel(X_scaled, IRIS_Y);
      const accuracy = evalAccuracy(model, X_scaled, IRIS_Y);
      setModelState({ model, accuracy });
      setTraining(false);
    }, 50);
  };

  const handleSample = (idx: number) => {
    setActiveSample(idx);
    setInputs(SAMPLE_BUTTONS[idx].data);
    setResult(null); setError('');
  };

  const handlePredict = () => {
    const vals = [parseFloat(inputs.sl), parseFloat(inputs.sw), parseFloat(inputs.pl), parseFloat(inputs.pw)];
    if (vals.some(isNaN)) { setError('Please enter valid numeric values for all features.'); return; }
    setError('');
    const probs = predict(modelState!.model, vals);
    setResult({ probs, predIdx: probs.indexOf(Math.max(...probs)) });
  };

  const fields: { key: keyof Inputs; label: string; placeholder: string }[] = [
    { key: 'sl', label: 'Sepal Length (cm)', placeholder: 'e.g. 5.1' },
    { key: 'sw', label: 'Sepal Width (cm)', placeholder: 'e.g. 3.5' },
    { key: 'pl', label: 'Petal Length (cm)', placeholder: 'e.g. 1.4' },
    { key: 'pw', label: 'Petal Width (cm)', placeholder: 'e.g. 0.2' },
  ];

  return (
    <View style={s.root}>
      {/* ── Abasyn Logo Background Watermark ── */}
      <View style={s.bgLogoWrap} pointerEvents="none">
        <Image
          source={ABASYN_LOGO}
          style={s.bgLogo}
          resizeMode="contain"
        />
      </View>

      {/* ── Gold top accent bar ── */}
      <View style={s.goldBar} />

      <ScrollView style={s.scroll} contentContainerStyle={s.container} showsVerticalScrollIndicator={false}>

        {/* ── Header ── */}
        <View style={s.header}>
          <View style={s.logoRow}>
            <Image source={ABASYN_LOGO} style={s.headerLogo} resizeMode="contain" />
            <View style={s.headerText}>
              <Text style={s.uniName}>ABASYN UNIVERSITY</Text>
              <Text style={s.uniMotto}>Passion To Design Futures</Text>
            </View>
          </View>
          <View style={s.divider} />
          <Text style={s.studentName}>Umar Khan</Text>
          <Text style={s.regNo}>Reg No: 9611</Text>
        </View>

        {/* ── Title Box ── */}
        <View style={s.titleBox}>
          <View style={s.titleBadge}>
            <Text style={s.titleEmoji}>🌺</Text>
          </View>
          <Text style={s.title}>Iris MLP Classifier</Text>
          <Text style={s.subtitle}>4 → 8 → 16 → 3  ·  ReLU  ·  Softmax</Text>
          <View style={s.archRow}>
            {['Input\n4', 'Hidden\n8', 'Hidden\n16', 'Output\n3'].map((lbl, i) => (
              <View key={i} style={s.archItem}>
                <View style={[s.archNode, { backgroundColor: ['#1a3a2a', '#1a2a3a', '#2a1a3a', '#3a1a1a'][i], borderColor: ['#00e5a0', '#4fc3f7', '#ce93d8', '#ef476f'][i] }]}>
                  <Text style={[s.archNodeTxt, { color: ['#00e5a0', '#4fc3f7', '#ce93d8', '#ef476f'][i] }]}>{lbl}</Text>
                </View>
                {i < 3 && <Text style={s.archArrow}>→</Text>}
              </View>
            ))}
          </View>
        </View>

        {/* ── Train Button ── */}
        <TouchableOpacity style={[s.btn, s.btnTrain, training && s.btnDisabled]} onPress={handleTrain} disabled={training}>
          {training ? <ActivityIndicator color="#0d0d1a" /> : <Text style={s.btnTextDark}>{modelState ? '↺ Retrain Model' : '▶ Train Neural Network'}</Text>}
        </TouchableOpacity>

        {modelState && (
          <View style={s.accuracyBadge}>
            <Text style={s.accuracyIcon}>✅</Text>
            <Text style={s.accuracyText}>Training Accuracy: {modelState.accuracy}%</Text>
          </View>
        )}

        {/* ── Sample Buttons ── */}
        <View style={s.card}>
          <Text style={s.cardTitle}>⚡ Quick Fill — Sample Data</Text>
          <Text style={s.sampleHint}>Tap a flower type to auto-fill typical values</Text>
          <View style={s.sampleRow}>
            {SAMPLE_BUTTONS.map((btn, i) => (
              <TouchableOpacity
                key={i}
                style={[s.sampleBtn, { borderColor: btn.color, backgroundColor: activeSample === i ? btn.color + '22' : 'transparent' }]}
                onPress={() => handleSample(i)}
              >
                <Text style={[s.sampleBtnText, { color: btn.color }]}>{btn.label}</Text>
                <Text style={[s.sampleBtnSub, { color: btn.color + '99' }]}>SL:{btn.data.sl} SW:{btn.data.sw}</Text>
                <Text style={[s.sampleBtnSub, { color: btn.color + '99' }]}>PL:{btn.data.pl} PW:{btn.data.pw}</Text>
              </TouchableOpacity>
            ))}
          </View>
        </View>

        {/* ── Input Fields ── */}
        <View style={s.card}>
          <Text style={s.cardTitle}>📏 Feature Measurements</Text>
          <View style={s.inputGrid}>
            {fields.map(f => (
              <View key={f.key} style={s.fieldBox}>
                <Text style={s.label}>{f.label}</Text>
                <TextInput
                  style={s.input}
                  keyboardType="numeric"
                  placeholder={f.placeholder}
                  placeholderTextColor="#333"
                  value={inputs[f.key]}
                  onChangeText={v => { setActiveSample(null); setInputs(prev => ({ ...prev, [f.key]: v })); }}
                />
              </View>
            ))}
          </View>
          {error !== '' && <Text style={s.errorText}>⚠ {error}</Text>}
        </View>

        {/* ── Predict Button ── */}
        <TouchableOpacity
          style={[s.btn, s.btnPredict, !modelState && s.btnDisabled]}
          onPress={handlePredict}
          disabled={!modelState}
        >
          <Text style={s.btnTextDark}>🔍 Classify Iris Species</Text>
        </TouchableOpacity>
        {!modelState && <Text style={s.hintText}>Train the model first to enable prediction</Text>}

        {/* ── Results ── */}
        {result && (
          <View style={[s.resultCard, { borderColor: CLASS_COLORS[result.predIdx] }]}>
            <View style={s.resultHeader}>
              <Text style={s.resultIcon}>🏆</Text>
              <Text style={s.resultTitle}>Prediction Result</Text>
            </View>
            <View style={[s.predBadge, { backgroundColor: CLASS_COLORS[result.predIdx] + '1a', borderColor: CLASS_COLORS[result.predIdx] }]}>
              <Text style={[s.predLabel, { color: CLASS_COLORS[result.predIdx] }]}>{CLASS_NAMES[result.predIdx]}</Text>
              <Text style={s.predConf}>{(result.probs[result.predIdx] * 100).toFixed(1)}% confidence</Text>
            </View>
            <View style={s.flowerContainer}>
              <Image source={FLOWER_IMAGES[result.predIdx]} style={s.flowerImage} resizeMode="cover" />
              <View style={[s.flowerBadge, { backgroundColor: CLASS_COLORS[result.predIdx] }]}>
                <Text style={s.flowerBadgeText}>{CLASS_NAMES[result.predIdx]}</Text>
              </View>
            </View>
            <Text style={s.probTitle}>ALL CLASS PROBABILITIES</Text>
            {CLASS_NAMES.map((name, i) => (
              <View key={i} style={s.probRow}>
                <View style={[s.probDot, { backgroundColor: CLASS_COLORS[i] }]} />
                <Text style={[s.probLabel, result.predIdx === i && { color: CLASS_COLORS[i], fontWeight: '700' }]}>{name}</Text>
                <View style={s.barBg}>
                  <View style={[s.barFill, { width: `${result.probs[i] * 100}%`, backgroundColor: CLASS_COLORS[i] }]} />
                </View>
                <Text style={s.probVal}>{(result.probs[i] * 100).toFixed(1)}%</Text>
              </View>
            ))}
          </View>
        )}

        {/* ── Footer ── */}
        <View style={s.footer}>
          <Image source={ABASYN_LOGO} style={s.footerLogo} resizeMode="contain" />
          <Text style={s.footerText}>MLP · SGD · Cross-Entropy · Iris Dataset</Text>
          <Text style={s.footerSub}>© Abasyn University  ·  CS / AI Project</Text>
        </View>

      </ScrollView>

      {/* ── Gold bottom accent bar ── */}
      <View style={s.goldBar} />
    </View>
  );
}

const styles = StyleSheet.create({
  splashContainer: { flex: 1, backgroundColor: '#0c1a12', justifyContent: 'center', alignItems: 'center' },
  splashLogo: { width: 220, height: 220 },
});

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#060610' },
  goldBar: { height: 3, backgroundColor: '#c9a227' },

  // Background watermark logo
  bgLogoWrap: {
    position: 'absolute', top: 0, left: 0, right: 0, bottom: 0,
    justifyContent: 'center', alignItems: 'center', zIndex: 0,
  },
  bgLogo: { width: 340, height: 340, opacity: 0.04 },

  scroll: { flex: 1, zIndex: 1 },
  container: { padding: 20, paddingBottom: 50 },

  // Header
  header: {
    backgroundColor: '#0c1a12',
    borderRadius: 16, padding: 18, marginBottom: 20,
    borderWidth: 1.5, borderColor: '#1a5c30',
    alignItems: 'center',
    shadowColor: '#00e5a0', shadowOpacity: 0.15, shadowRadius: 12,
  },
  logoRow: { flexDirection: 'row', alignItems: 'center', marginBottom: 12 },
  headerLogo: { width: 60, height: 60, marginRight: 14 },
  headerText: { flex: 1 },
  uniName: { color: '#c9a227', fontSize: 16, fontWeight: '800', letterSpacing: 1.5 },
  uniMotto: { color: '#5a8a60', fontSize: 11, marginTop: 2, letterSpacing: 0.5, fontStyle: 'italic' },
  divider: { width: '100%', height: 1, backgroundColor: '#1a5c30', marginBottom: 10 },
  studentName: { color: '#ffffff', fontSize: 18, fontWeight: '700', letterSpacing: 1 },
  regNo: { color: '#c9a227', fontSize: 13, marginTop: 2, letterSpacing: 2 },

  // Title
  titleBox: { alignItems: 'center', marginBottom: 24 },
  titleBadge: {
    width: 64, height: 64, borderRadius: 32,
    backgroundColor: '#0c1a12', borderWidth: 2, borderColor: '#c9a227',
    justifyContent: 'center', alignItems: 'center', marginBottom: 12,
  },
  titleEmoji: { fontSize: 32 },
  title: { color: '#ffffff', fontSize: 26, fontWeight: '900', letterSpacing: 0.5 },
  subtitle: { color: '#4a6a50', fontSize: 12, marginTop: 4, letterSpacing: 1.5 },
  archRow: { flexDirection: 'row', alignItems: 'center', marginTop: 16, gap: 4 },
  archItem: { flexDirection: 'row', alignItems: 'center', gap: 4 },
  archNode: {
    paddingHorizontal: 10, paddingVertical: 8, borderRadius: 8,
    borderWidth: 1.5, alignItems: 'center', minWidth: 52,
  },
  archNodeTxt: { fontSize: 10, fontWeight: '700', textAlign: 'center', letterSpacing: 0.5 },
  archArrow: { color: '#333', fontSize: 14 },

  // Buttons
  btn: { paddingVertical: 15, borderRadius: 12, alignItems: 'center', marginBottom: 12 },
  btnTrain: { backgroundColor: '#00e5a0' },
  btnPredict: { backgroundColor: '#c9a227' },
  btnDisabled: { opacity: 0.4 },
  btnTextDark: { color: '#060610', fontWeight: '800', fontSize: 15, letterSpacing: 0.5 },

  // Accuracy badge
  accuracyBadge: {
    flexDirection: 'row', alignItems: 'center', justifyContent: 'center',
    backgroundColor: '#0c1a12', borderRadius: 10, padding: 12,
    marginBottom: 16, borderWidth: 1, borderColor: '#00e5a0', gap: 8,
  },
  accuracyIcon: { fontSize: 16 },
  accuracyText: { color: '#00e5a0', fontSize: 14, fontWeight: '700' },

  // Cards
  card: {
    backgroundColor: '#0c0c20', borderRadius: 14, padding: 18,
    marginBottom: 16, borderWidth: 1, borderColor: '#1a1a3a',
  },
  cardTitle: { color: '#c9a227', fontSize: 12, letterSpacing: 2, marginBottom: 8, fontWeight: '700' },
  sampleHint: { color: '#333', fontSize: 11, marginBottom: 14 },
  sampleRow: { flexDirection: 'row', gap: 8 },
  sampleBtn: { flex: 1, borderWidth: 1.5, borderRadius: 10, paddingVertical: 12, paddingHorizontal: 8, alignItems: 'center' },
  sampleBtnText: { fontSize: 13, fontWeight: '700', textAlign: 'center' },
  sampleBtnSub: { fontSize: 10, marginTop: 2, textAlign: 'center' },

  // Input grid
  inputGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  fieldBox: { width: '48%' },
  label: { color: '#888', fontSize: 12, marginBottom: 6 },
  input: {
    backgroundColor: '#060610', borderRadius: 8, borderWidth: 1,
    borderColor: '#1a1a3a', color: '#fff', fontSize: 15,
    paddingHorizontal: 12, paddingVertical: 10,
  },
  errorText: { color: '#ef476f', fontSize: 12, marginTop: 8 },
  hintText: { color: '#333', fontSize: 11, textAlign: 'center', marginTop: -6, marginBottom: 12 },

  // Results
  resultCard: {
    backgroundColor: '#0c0c20', borderRadius: 14, padding: 20,
    marginBottom: 20, borderWidth: 2,
  },
  resultHeader: { flexDirection: 'row', alignItems: 'center', gap: 8, marginBottom: 16 },
  resultIcon: { fontSize: 20 },
  resultTitle: { color: '#aaa', fontSize: 13, fontWeight: '700', letterSpacing: 2, textTransform: 'uppercase' },
  predBadge: { borderRadius: 12, borderWidth: 2, padding: 16, alignItems: 'center', marginBottom: 20 },
  predLabel: { fontSize: 24, fontWeight: '900' },
  predConf: { color: '#888', fontSize: 13, marginTop: 4 },
  flowerContainer: { alignItems: 'center', marginBottom: 20, borderRadius: 16, overflow: 'hidden', position: 'relative' },
  flowerImage: { width: '100%', height: 200, borderRadius: 16 },
  flowerBadge: { position: 'absolute', bottom: 10, alignSelf: 'center', paddingHorizontal: 16, paddingVertical: 6, borderRadius: 20 },
  flowerBadgeText: { color: '#fff', fontWeight: '700', fontSize: 14, letterSpacing: 1 },
  probTitle: { color: '#333', fontSize: 10, letterSpacing: 2, marginBottom: 12, textTransform: 'uppercase' },
  probRow: { flexDirection: 'row', alignItems: 'center', marginBottom: 12, gap: 6 },
  probDot: { width: 8, height: 8, borderRadius: 4 },
  probLabel: { color: '#888', fontSize: 11, width: 100 },
  barBg: { flex: 1, backgroundColor: '#1e1e38', borderRadius: 4, height: 10, overflow: 'hidden' },
  barFill: { height: 10, borderRadius: 4 },
  probVal: { color: '#888', fontSize: 11, width: 44, textAlign: 'right' },

  // Footer
  footer: { alignItems: 'center', paddingTop: 24, borderTopWidth: 1, borderTopColor: '#1a1a2a' },
  footerLogo: { width: 50, height: 50, marginBottom: 8, opacity: 0.6 },
  footerText: { color: '#2a3a2a', fontSize: 11, letterSpacing: 1.5 },
  footerSub: { color: '#1a2a1a', fontSize: 10, marginTop: 4, letterSpacing: 1 },
});