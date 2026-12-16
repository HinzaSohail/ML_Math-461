export type TopicGroup = 'Foundations' | 'Supervised' | 'Unsupervised' | 'Vision';

export type SolverKey =
  | 'ols'
  | 'logistic'
  | 'knn'
  | 'naive_bayes'
  | 'svm_linear'
  | 'svm_rbf'
  | 'decision_tree'
  | 'random_forest'
  | 'pca'
  | 'kmeans'
  | 'manifold'
  | 'nms';

export interface SyllabusTopic {
  id: number;
  title: string;
  group: TopicGroup;
  labKey: SolverKey;
  defaultDataset?: string;
  formula: string;
  latex: string;
  intuition: string;
  failureMode: string;
  workedExample: string;
  whatIfPrompt: string;
  pythonCode: string;
}

export interface QuizItem {
  id: number;
  group: TopicGroup;
  question: string;
  options: [string, string, string];
  correctIndex: number;
  explanation: string;
}

export interface VivaCard {
  id: number;
  category: string;
  question: string;
  defense: string;
}

export const TOPICS_19: SyllabusTopic[] = [
  {
    id: 1,
    title: 'Empirical Risk & Regularization',
    group: 'Foundations',
    labKey: 'ols',
    defaultDataset: 'regression',
    formula: 'J(θ) = (1/n) Σ L(yᵢ, f_θ(xᵢ)) + λ Ω(θ)',
    latex: 'J(\\boldsymbol{\\theta}) = \\frac{1}{n}\\sum_{i=1}^{n} \\mathcal{L}\\!\\left(y_i, f_{\\boldsymbol{\\theta}}(\\mathbf{x}_i)\\right) + \\lambda \\,\\Omega(\\boldsymbol{\\theta})',
    intuition:
      'Supervised learning balances training data fidelity against parameter complexity. The penalty λΩ(θ) shrinks weights so models generalize beyond noisy training samples.',
    failureMode:
      'Setting λ too high causes underfitting (high bias); omitting λ on collinear or high-degree polynomials causes explosive weight variance.',
    workedExample:
      'Given residuals r = [1.0, −0.5, 0.5] and weights θ = [2.0, −1.0] with L2 λ = 0.2: MSE = (1 + 0.25 + 0.25)/3 = 0.50; L2 penalty = 0.2(4 + 1) = 1.00; J(θ) = 1.50.',
    whatIfPrompt:
      'Increase polynomial degree to 6 and watch L2 regularization curb wild boundary oscillation in the Live Sandbox.',
    pythonCode: `from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

model = make_pipeline(PolynomialFeatures(5), StandardScaler(), Ridge(alpha=1.5))
model.fit(X_train, y_train)`
  },
  {
    id: 2,
    title: 'Vector Geometry & Cosine Similarity',
    group: 'Foundations',
    labKey: 'knn',
    defaultDataset: 'linear',
    formula: 'cos(θ) = (u · v) / (‖u‖₂ ‖v‖₂),   d₂(u, v) = √Σ(uⱼ − vⱼ)²',
    latex: '\\cos(\\theta) = \\frac{\\mathbf{u} \\cdot \\mathbf{v}}{\\|\\mathbf{u}\\|_2 \\,\\|\\mathbf{v}\\|_2}, \\qquad d_2(\\mathbf{u}, \\mathbf{v}) = \\sqrt{\\sum_{j=1}^{p} (u_j - v_j)^2}',
    intuition:
      'Feature records live as points in ℝᵖ. Euclidean distance measures spatial separation, while cosine similarity isolates directional alignment independent of document or vector length.',
    failureMode:
      'In high dimensions (p ≫ 50), pairwise Euclidean distances concentrate around their mean (curse of dimensionality), eroding nearest-neighbor contrast.',
    workedExample:
      'For u = (3, 4) and v = (6, 8): u·v = 18 + 32 = 50, ‖u‖ = 5, ‖v‖ = 10, so cos(θ) = 50/50 = 1.00 even though d₂(u, v) = 5.0.',
    whatIfPrompt:
      'Switch distance metrics in k-NN and observe how decision boundaries bend near sparse clusters.',
    pythonCode: `import numpy as np

def cosine_sim(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))`
  },
  {
    id: 3,
    title: 'Text Representation & TF-IDF',
    group: 'Foundations',
    labKey: 'naive_bayes',
    defaultDataset: 'blobs',
    formula: 'tfidf(t, d) = tf(t, d) · log((N + 1) / (df(t) + 1)) + 1',
    latex: '\\operatorname{tfidf}(t, d) = \\operatorname{tf}(t, d) \\cdot \\left[\\ln\\!\\left(\\frac{N + 1}{\\operatorname{df}(t) + 1}\\right) + 1\\right]',
    intuition:
      'TF-IDF weights words that appear frequently within a specific document while down-weighting ubiquitous corpus stop-words, forming sparse discriminative vectors.',
    failureMode:
      'Bag-of-words TF-IDF discards word order and polysemy; vocabulary leakage occurs if IDF weights are computed on the combined train+test corpus.',
    workedExample:
      'Term "gradient" appears 3 times in a 100-word note (TF = 0.03) and in 10 of 1,000 corpus documents: IDF ≈ log(1001/11) + 1 = 5.51 → weight = 0.165.',
    whatIfPrompt:
      'Explore Gaussian Naive Bayes feature likelihood contours in the Sandbox to see how conditional feature weights separate classes.',
    pythonCode: `from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB(alpha=0.5))
clf.fit(docs_train, labels_train)`
  },
  {
    id: 4,
    title: 'Leakage-Free Pipelines & Cross-Validation',
    group: 'Foundations',
    labKey: 'logistic',
    defaultDataset: 'linear',
    formula: 'CV_K = (1/K) Σₖ L(y_val⁽ᵏ⁾, f_θ(k)(T_train⁽ᵏ⁾(x_val⁽ᵏ⁾)))',
    latex: '\\operatorname{CV}_K = \\frac{1}{K}\\sum_{k=1}^{K} \\mathcal{L}\\!\\left(\\mathbf{y}_{\\mathrm{val}}^{(k)},\\, f_{\\hat{\\boldsymbol{\\theta}}^{(k)}}\\!\\left(T_{\\mathrm{train}}^{(k)}(\\mathbf{X}_{\\mathrm{val}}^{(k)})\\right)\\right)',
    intuition:
      'Every imputer, scaler, and selector must fit exclusively on each training fold and only transform validation/test partitions. Pipelines enforce this structural guarantee.',
    failureMode:
      'Fitting StandardScaler or SMOTE before splitting leaks test distribution statistics into training, inflating validation scores artificially.',
    workedExample:
      'If 5-fold CV reports 92.4% inside a Pipeline vs 97.1% when scaled prior to splitting, the +4.7% delta is pure data leakage.',
    whatIfPrompt:
      'Open the Pipeline Leakage Auditor below to compare valid in-fold scaling against leaked global scaling.',
    pythonCode: `from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(C=1.0))
])
scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))`
  },
  {
    id: 5,
    title: 'Data Acquisition & Scraping Ethics',
    group: 'Foundations',
    labKey: 'ols',
    defaultDataset: 'regression',
    formula: 'Compliance(D) = Auth(ToS) ∧ RateLimit(Δt ≥ τ) ∧ PII_Redacted(D)',
    latex: '\\operatorname{Compliance}(\\mathcal{D}) = \\operatorname{Auth}(\\mathrm{ToS}) \\land \\operatorname{RateLimit}(\\Delta t \\ge \\tau) \\land \\operatorname{Redacted}_{\\mathrm{PII}}(\\mathcal{D})',
    intuition:
      'Empirical ML relies on clean provenance: verify robots.txt, honor rate limits, strip personally identifiable attributes, and version raw snapshots before transformation.',
    failureMode:
      'Selection bias in scraped logs or unversioned HTML parser drift silently corrupts downstream labels and breaks reproducibility.',
    workedExample:
      'A scraper throttled to 1 req/2s collects 1,800 records/hour without service disruption while logging SHA-256 checksums per batch.',
    whatIfPrompt:
      'Test adding noise and outliers in Linear Regression to see how uncleaned acquisition artifacts tilt the OLS slope.',
    pythonCode: `import hashlib, time, requests

def fetch_respectful(url: str, delay_sec: float = 1.5) -> str:
    time.sleep(delay_sec)
    resp = requests.get(url, headers={"User-Agent": "MATH461-Academic-Lab/1.0"}, timeout=10)
    resp.raise_for_status()
    return resp.text`
  },
  {
    id: 6,
    title: 'Feature Scaling & Log-Returns',
    group: 'Foundations',
    labKey: 'svm_linear',
    defaultDataset: 'linear',
    formula: 'z = (x − μ) / σ,    r_t = ln(P_t / P_{t−1})',
    latex: 'z_{i,j} = \\frac{x_{i,j} - \\mu_j}{\\sigma_j}, \\qquad r_t = \\ln\\!\\left(\\frac{P_t}{P_{t-1}}\\right) = \\ln P_t - \\ln P_{t-1}',
    intuition:
      'Distance- and gradient-based solvers require comparable feature scales. In financial time series, log-returns convert trending non-stationary prices into additive stationary series.',
    failureMode:
      'Unscaled features (e.g., volume in millions vs. price in dollars) cause ill-conditioned Hessians and slow zig-zagging gradient descent.',
    workedExample:
      'Price rises from 120 to 132: simple return = +10.0%, log-return = ln(132/120) = +9.53%. Two consecutive +10% and −10% simple returns lose −1%, while log-returns sum cleanly.',
    whatIfPrompt:
      'Inspect Z-score vs Min-Max transformation behavior in the Preprocessing Auditor panel.',
    pythonCode: `import numpy as np
from sklearn.preprocessing import StandardScaler

log_returns = np.diff(np.log(prices))
X_scaled = StandardScaler().fit_transform(X_train)`
  },
  {
    id: 7,
    title: 'Bias-Variance Tradeoff & Generalization',
    group: 'Foundations',
    labKey: 'decision_tree',
    defaultDataset: 'moons',
    formula: 'E[(y − f̂(x))²] = Bias²[f̂(x)] + Var[f̂(x)] + σ_ε²',
    latex: '\\mathbb{E}\\!\\left[(y - \\hat{f}(\\mathbf{x}))^2\\right] = \\left(\\operatorname{Bias}\\!\\left[\\hat{f}(\\mathbf{x})\\right]\\right)^2 + \\operatorname{Var}\\!\\left[\\hat{f}(\\mathbf{x})\\right] + \\sigma_{\\varepsilon}^2',
    intuition:
      'Simple models suffer high bias (systematic error); overly flexible models memorize sample quirks, producing high variance across training draws.',
    failureMode:
      'Tuning hyperparameters directly on the test set turns the final evaluation into another optimistic training fit.',
    workedExample:
      'A depth-1 decision stump achieves 74% train / 73% CV (high bias). A depth-14 unpruned tree hits 100% train / 78% CV (high variance). Depth-4 balances at 93% / 91%.',
    whatIfPrompt:
      'Slide Decision Tree max_depth from 1 to 7 in the Live Sandbox and watch staircase overfitting emerge.',
    pythonCode: `from sklearn.model_selection import validation_curve
from sklearn.tree import DecisionTreeClassifier
import numpy as np

train_s, val_s = validation_curve(
    DecisionTreeClassifier(random_state=42), X, y,
    param_name="max_depth", param_range=np.arange(1, 10), cv=5
)`
  },
  {
    id: 8,
    title: 'k-Nearest Neighbors (Non-Parametric Voting)',
    group: 'Supervised',
    labKey: 'knn',
    defaultDataset: 'moons',
    formula: 'ŷ(x) = argmax_c Σ_{i ∈ N_k(x)} wᵢ · 𝕀(yᵢ = c),   wᵢ = 1 / (d(x, xᵢ) + ε)',
    latex: '\\hat{y}(\\mathbf{x}) = \\arg\\max_{c \\in \\mathcal{C}} \\sum_{i \\in \\mathcal{N}_k(\\mathbf{x})} w_i \\,\\mathbb{I}(y_i = c), \\qquad w_i = \\frac{1}{d(\\mathbf{x}, \\mathbf{x}_i) + \\varepsilon}',
    intuition:
      'k-NN stores the training manifold directly and classifies queries by local neighborhood consensus, naturally adapting to curved non-linear regions.',
    failureMode:
      'k = 1 creates brittle isolated islands around noisy labels; unscaled coordinates distort distances; inference scales O(np) per query.',
    workedExample:
      'With k = 5 neighbors having labels [1, 1, 0, 1, 0], unweighted majority predicts class 1 with posterior probability 3/5 = 0.60.',
    whatIfPrompt:
      'Hover over the Sandbox canvas in k-NN mode to inspect real-time rays connecting your cursor to its k nearest neighbors!',
    pythonCode: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance"))
knn.fit(X_train, y_train)`
  },
  {
    id: 9,
    title: 'Gaussian Naive Bayes & Generative Priors',
    group: 'Supervised',
    labKey: 'naive_bayes',
    defaultDataset: 'blobs',
    formula: 'P(y = c | x) ∝ P(y = c) ∏ⱼ 𝒩(xⱼ | μ_{c,j}, σ²_{c,j})',
    latex: 'P(y = c \\mid \\mathbf{x}) \\propto P(y = c) \\prod_{j=1}^{p} \\frac{1}{\\sqrt{2\\pi\\sigma_{c,j}^2}} \\exp\\!\\left(-\\frac{(x_j - \\mu_{c,j})^2}{2\\sigma_{c,j}^2}\\right)',
    intuition:
      'Naive Bayes models each class as a factorized Gaussian density and applies Bayes’ rule. Even when conditional independence is violated, rank-order probabilities often remain strong.',
    failureMode:
      'Zero-variance features cause division-by-zero unless variance smoothing (ε) is added; strong diagonal feature correlation shifts decision curves.',
    workedExample:
      'With equal priors 0.5 and class means μ₀ = (−1, 0), μ₁ = (+1, 0), unit variance: query x = (0.5, 0) yields log-odds +1.0 → P(y=1|x) = σ(1.0) = 0.731.',
    whatIfPrompt:
      'Paint skewed cluster points in the Sandbox to see elliptical Gaussian contours shift in real time.',
    pythonCode: `from sklearn.naive_bayes import GaussianNB

gnb = GaussianNB(var_smoothing=1e-9)
gnb.fit(X_train, y_train)
probs = gnb.predict_proba(X_test)[:, 1]`
  },
  {
    id: 10,
    title: 'Ordinary Least Squares & Gradient Descent',
    group: 'Supervised',
    labKey: 'ols',
    defaultDataset: 'regression',
    formula: 'θ* = (XᵀX)⁻¹ Xᵀy,    θ_{t+1} = θ_t − η ∇_θ MSE(θ_t)',
    latex: '\\boldsymbol{\\theta}^* = (\\mathbf{X}^\\top \\mathbf{X})^{-1}\\mathbf{X}^\\top \\mathbf{y}, \\qquad \\boldsymbol{\\theta}_{t+1} = \\boldsymbol{\\theta}_t - \\eta \\nabla_{\\boldsymbol{\\theta}}\\!\\left(\\frac{1}{n}\\|\\mathbf{X}\\boldsymbol{\\theta}_t - \\mathbf{y}\\|_2^2\\right)',
    intuition:
      'OLS projects the target vector y orthogonally onto the column space of X. When n or p is large, iterative gradient descent descends the convex quadratic bowl.',
    failureMode:
      'Collinear features make XᵀX singular; learning rates η > 2/λ_max(H) cause divergence; squared residuals amplify extreme outliers.',
    workedExample:
      'For points (1, 2), (2, 4), (3, 5): x̄ = 2, ȳ = 3.67, slope w = Σ(xᵢ−x̄)(yᵢ−ȳ) / Σ(xᵢ−x̄)² = 3.0 / 2.0 = 1.50, intercept b = 0.67.',
    whatIfPrompt:
      'Click "Step" or "Animate" in the OLS Sandbox to watch the regression curve converge along the live MSE loss curve!',
    pythonCode: `import numpy as np

def gradient_descent_ols(X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 200):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        grad = (2.0 / len(y)) * X.T @ (X @ w - y)
        w -= lr * grad
    return w`
  },
  {
    id: 11,
    title: 'Logistic Regression & Decision Thresholds',
    group: 'Supervised',
    labKey: 'logistic',
    defaultDataset: 'linear',
    formula: 'P(y = 1 | x) = σ(wᵀx + b) = 1 / (1 + e^{−(wᵀx + b)})',
    latex: 'P(y = 1 \\mid \\mathbf{x}) = \\sigma(\\mathbf{w}^\\top \\mathbf{x} + b) = \\frac{1}{1 + \\exp\\!\\left(-(\\mathbf{w}^\\top \\mathbf{x} + b)\\right)}',
    intuition:
      'Logistic regression maps linear log-odds through the sigmoid function and minimizes convex binary cross-entropy. Classification decisions depend on threshold τ.',
    failureMode:
      'Cannot separate non-linear manifolds (like concentric circles) without explicit basis expansion; perfectly separable data causes weights to grow unbounded without L2 penalty.',
    workedExample:
      'If wᵀx + b = 1.386, predicted probability is 1 / (1 + e⁻¹·³⁸⁶) = 0.80. At τ = 0.50 it predicts positive; at high-precision τ = 0.85 it abstains.',
    whatIfPrompt:
      'Adjust threshold τ in the Logistic Sandbox or ROC Analyzer to trade Precision for Recall instantaneously.',
    pythonCode: `from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(C=1.0, max_iter=1000)
clf.fit(X_train, y_train)
y_pred = (clf.predict_proba(X_test)[:, 1] >= 0.40).astype(int)`
  },
  {
    id: 12,
    title: 'Linear SVM & Maximum Margin Geometry',
    group: 'Supervised',
    labKey: 'svm_linear',
    defaultDataset: 'linear',
    formula: 'min_{w,b} ½‖w‖² + C Σ ξᵢ   s.t.   yᵢ(wᵀxᵢ + b) ≥ 1 − ξᵢ',
    latex: '\\min_{\\mathbf{w},\\, b,\\, \\boldsymbol{\\xi}} \\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + C \\sum_{i=1}^{n} \\xi_i \\quad \\text{s.t.} \\quad y_i(\\mathbf{w}^\\top \\mathbf{x}_i + b) \\ge 1 - \\xi_i,\\;\\; \\xi_i \\ge 0',
    intuition:
      'Support Vector Machines maximize the perpendicular street width 2/‖w‖ separating classes. Only boundary-touching support vectors determine the hyperplane.',
    failureMode:
      'Large C forces a narrow margin that chases noisy outliers; unscaled features skew the geometric margin norm ‖w‖.',
    workedExample:
      'If w = (3, 4), then ‖w‖₂ = 5 and total geometric margin between +1 and −1 hyperplanes is 2 / 5 = 0.40 units.',
    whatIfPrompt:
      'Toggle Linear SVM in the Sandbox and observe the dashed +1 / −1 margin gutters and circled support vectors.',
    pythonCode: `from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

svm_lin = make_pipeline(StandardScaler(), LinearSVC(C=1.0, dual="auto"))
svm_lin.fit(X_train, y_train)`
  },
  {
    id: 13,
    title: 'Kernel Trick & RBF Support Vectors',
    group: 'Supervised',
    labKey: 'svm_rbf',
    defaultDataset: 'circles',
    formula: 'K(x, z) = exp(−γ ‖x − z‖²) = ⟨φ(x), φ(z)⟩_ℋ',
    latex: 'K(\\mathbf{x}, \\mathbf{z}) = \\exp\\!\\left(-\\gamma \\|\\mathbf{x} - \\mathbf{z}\\|_2^2\\right) = \\langle \\phi(\\mathbf{x}), \\phi(\\mathbf{z}) \\rangle_{\\mathcal{H}}, \\qquad f(\\mathbf{x}) = \\sum_{i \\in \\mathrm{SV}} \\alpha_i y_i K(\\mathbf{x}_i, \\mathbf{x}) + b',
    intuition:
      'Instead of explicitly computing infinite-dimensional coordinates, the RBF kernel evaluates inner products in lifted Hilbert space—turning concentric circles into linearly separable planes.',
    failureMode:
      'Excessive γ shrinks each support vector’s influence into sharp isolated islands around training points; training scales O(n²)–O(n³).',
    workedExample:
      'For x = (0, 0) and support vector z = (1, 0) with γ = 0.5: K(x, z) = exp(−0.5 · 1) = 0.6065.',
    whatIfPrompt:
      'Switch the Sandbox to "3D View" on Concentric Circles to see the radial lifting φ(x₁, x₂, r²) separate classes with a flat plane!',
    pythonCode: `from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rbf_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma=1.2))
rbf_svm.fit(X_train, y_train)`
  },
  {
    id: 14,
    title: 'Decision Trees & Impurity Splitting',
    group: 'Supervised',
    labKey: 'decision_tree',
    defaultDataset: 'moons',
    formula: 'Gini(t) = 1 − Σ_c p_c²,    H(t) = −Σ_c p_c log₂(p_c)',
    latex: '\\operatorname{Gini}(t) = 1 - \\sum_{c=1}^{C} p_{t,c}^2, \\qquad H(t) = -\\sum_{c=1}^{C} p_{t,c}\\log_2(p_{t,c})',
    intuition:
      'CART greedily partitions feature space with axis-aligned threshold splits xⱼ ≤ s that maximize impurity reduction (Information Gain) at each internal node.',
    failureMode:
      'Diagonal boundaries require staircase approximations; small data perturbations can flip top splits (high estimator variance).',
    workedExample:
      'A node with 6 positives and 4 negatives has Gini = 1 − (0.6² + 0.4²) = 0.48 and Entropy = −(0.6 log₂0.6 + 0.4 log₂0.4) = 0.971 bits.',
    whatIfPrompt:
      'Watch orthogonal split partitions subdivide the 2D plane as you increase max_depth in the Sandbox.',
    pythonCode: `from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=3)
tree.fit(X_train, y_train)`
  },
  {
    id: 15,
    title: 'Random Forests & Out-of-Bag Validation',
    group: 'Supervised',
    labKey: 'random_forest',
    defaultDataset: 'moons',
    formula: 'f̂_RF(x) = (1/B) Σ_{b=1}^B T_b(x; Θ_b),   P(OOB) ≈ e⁻¹ ≈ 36.8%',
    latex: '\\hat{f}_{\\mathrm{RF}}(\\mathbf{x}) = \\frac{1}{B}\\sum_{b=1}^{B} T_b(\\mathbf{x}; \\Theta_b), \\qquad \\lim_{n\\to\\infty}\\left(1 - \\frac{1}{n}\\right)^n = e^{-1} \\approx 0.368',
    intuition:
      'Random Forests combine bootstrap aggregation (bagging) with random feature subsampling (m ≈ √p) at every split, decorrelating trees to slash variance without increasing bias.',
    failureMode:
      'Trees cannot extrapolate monotonic trends beyond the training range; large forests trade interpretability and memory for stability.',
    workedExample:
      'Averaging 25 independent trees each with variance σ² = 0.16 drops ensemble prediction variance by 1/25 down to 0.0064 (if correlation ρ = 0).',
    whatIfPrompt:
      'Compare Decision Tree (depth=4) vs Random Forest (25 trees) in the Sandbox to watch staircase edges smooth out.',
    pythonCode: `from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, max_features="sqrt", oob_score=True, random_state=42)
rf.fit(X_train, y_train)
print("OOB Accuracy:", rf.oob_score_)`
  },
  {
    id: 16,
    title: 'Principal Component Analysis (PCA & SVD)',
    group: 'Unsupervised',
    labKey: 'pca',
    defaultDataset: 'blobs',
    formula: 'Σ vₖ = λₖ vₖ,   Σ = (1/n) XᵀX,   Ratio_k = λₖ / Σⱼ λⱼ',
    latex: '\\boldsymbol{\\Sigma}\\mathbf{v}_k = \\lambda_k \\mathbf{v}_k, \\qquad \\boldsymbol{\\Sigma} = \\frac{1}{n}\\tilde{\\mathbf{X}}^\\top \\tilde{\\mathbf{X}}, \\qquad \\operatorname{Ratio}_k = \\frac{\\lambda_k}{\\sum_{j=1}^{p} \\lambda_j}',
    intuition:
      'PCA finds orthogonal axes capturing maximal data variance—equivalently minimizing sum of squared orthogonal reconstruction errors onto a k-dimensional subspace.',
    failureMode:
      'PCA is strictly linear and variance-driven; it misses curved manifolds and fails if large-unit features are not standardized beforehand.',
    workedExample:
      'Covariance eigenvalues [4.5, 1.2, 0.3] sum to 6.0. PC1 retains 75.0%, and top 2 PCs capture (4.5 + 1.2)/6.0 = 95.0% of total variance.',
    whatIfPrompt:
      'Explore PCA in the Sandbox to see live principal eigenvectors and orthogonal projection error lines, or test the 2×2 Eigen-Spectrum Lab.',
    pythonCode: `from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

pca_pipe = make_pipeline(StandardScaler(), PCA(n_components=2))
Z = pca_pipe.fit_transform(X)`
  },
  {
    id: 17,
    title: 'Manifold Learning (Isomap & LLE)',
    group: 'Unsupervised',
    labKey: 'manifold',
    defaultDataset: 'swiss_roll',
    formula: 'd_G(i, j) = min_{path} Σ_e ‖x_{e₁} − x_{e₂}‖₂   (Isomap Geodesic)',
    latex: 'd_G(i, j) = \\min_{\\pi \\in \\mathcal{P}_{i \\to j}} \\sum_{(u,v) \\in \\pi} \\|\\mathbf{x}_u - \\mathbf{x}_v\\|_2, \\qquad \\mathbf{B} = -\\frac{1}{2}\\mathbf{H}\\mathbf{D}_G^{(2)}\\mathbf{H}',
    intuition:
      'High-dimensional observations often lie near low-dimensional curved manifolds like a Swiss Roll. Isomap replaces straight-line Euclidean shortcuts with k-NN graph geodesic distances before MDS.',
    failureMode:
      'Too large a neighborhood k creates "short-circuit" edges jumping across spiral layers; too small k fractures the neighborhood graph.',
    workedExample:
      'Two points on adjacent Swiss Roll layers sit 0.4 units apart in ℝ³ Euclidean space, yet require 4.8 units traveling along the surface geodesic.',
    whatIfPrompt:
      'Drag the 3D Swiss Roll in the Sandbox and adjust k-NN neighbors to watch short-circuit edges appear or vanish!',
    pythonCode: `from sklearn.manifold import Isomap, LocallyLinearEmbedding

iso = Isomap(n_neighbors=10, n_components=2)
Z_iso = iso.fit_transform(X_swiss)
lle = LocallyLinearEmbedding(n_neighbors=12, n_components=2, method="standard")
Z_lle = lle.fit_transform(X_swiss)`
  },
  {
    id: 18,
    title: 'k-Means Clustering & Silhouette Analysis',
    group: 'Unsupervised',
    labKey: 'kmeans',
    defaultDataset: 'blobs',
    formula: 'WCSS = Σ_{k=1}^K Σ_{x ∈ C_k} ‖x − μₖ‖²,   s(i) = (b(i) − a(i)) / max(a(i), b(i))',
    latex: '\\operatorname{WCSS} = \\sum_{k=1}^{K} \\sum_{\\mathbf{x} \\in C_k} \\|\\mathbf{x} - \\boldsymbol{\\mu}_k\\|_2^2, \\qquad s(i) = \\frac{b(i) - a(i)}{\\max\\!\\left(a(i),\\, b(i)\\right)}',
    intuition:
      'Lloyd’s alternating optimization assigns each point to its nearest centroid, then updates each centroid to the cluster mean until within-cluster inertia stabilizes.',
    failureMode:
      'Non-convex objective can stall in poor local minima (mitigated by k-Means++); assumes spherical clusters of similar size.',
    workedExample:
      'If point x has mean intra-cluster distance a = 0.30 and nearest-other-cluster distance b = 1.20, Silhouette s(x) = (1.20 − 0.30)/1.20 = +0.75.',
    whatIfPrompt:
      'Step through k-Means iterations in the Sandbox to watch Voronoi partitions, centroid trails, WCSS inertia, and Silhouette converge live.',
    pythonCode: `from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
labels = km.fit_predict(X_scaled)
sil = silhouette_score(X_scaled, labels)`
  },
  {
    id: 19,
    title: 'Vision Detection, NMS IoU & Temporal Splits',
    group: 'Vision',
    labKey: 'nms',
    defaultDataset: 'vision',
    formula: 'IoU(A, B) = |A ∩ B| / |A ∪ B|,   TimeSeriesSplit: train[0..t] → val[t+1..t+h]',
    latex: '\\operatorname{IoU}(A, B) = \\frac{|A \\cap B|}{|A \\cup B|} = \\frac{|A \\cap B|}{|A| + |B| - |A \\cap B|}, \\qquad \\mathcal{I}_{\\mathrm{train}}^{(k)} = [0, t_k],\\;\\; \\mathcal{I}_{\\mathrm{val}}^{(k)} = (t_k, t_k + h]',
    intuition:
      'Object/face detectors emit overlapping candidate boxes that Non-Maximum Suppression filters via IoU thresholds. Temporal forecasting requires chronological expanding windows to prevent future leakage.',
    failureMode:
      'Randomly shuffling stock or sensor time series leaks future regimes into training; overly aggressive IoU thresholds delete true adjacent faces.',
    workedExample:
      'Two boxes of area 100 each overlap by area 60: Union = 100 + 100 − 60 = 140, so IoU = 60/140 = 0.429. At NMS threshold 0.40, the lower-confidence box is suppressed.',
    whatIfPrompt:
      'Launch the NMS Bounding-Box Simulator in the Sandbox and tune Confidence τ and IoU threshold live!',
    pythonCode: `from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, val_idx in tscv.split(X_series):
    assert train_idx.max() < val_idx.min()`
  }
];

export const SOLVER_LATEX: Record<SolverKey, { title: string; unicode: string; latex: string }> = {
  ols: {
    title: 'Polynomial OLS & Ridge Gradient',
    unicode: 'θ* = (XᵀX + λI)⁻¹Xᵀy,  θ_{t+1} = θ_t − η∇MSE',
    latex: '\\boldsymbol{\\theta}^* = (\\mathbf{X}^\\top\\mathbf{X} + \\lambda\\mathbf{I})^{-1}\\mathbf{X}^\\top\\mathbf{y}, \\quad \\boldsymbol{\\theta}_{t+1} = \\boldsymbol{\\theta}_t - \\frac{2\\eta}{n}\\mathbf{X}^\\top(\\mathbf{X}\\boldsymbol{\\theta}_t - \\mathbf{y})'
  },
  logistic: {
    title: 'Logistic Log-Likelihood & Threshold',
    unicode: 'ŷ = 𝕀[σ(wᵀx + b) ≥ τ],  σ(z) = 1/(1 + e⁻ᶻ)',
    latex: '\\hat{y}(\\mathbf{x}) = \\mathbb{I}\\!\\left[\\frac{1}{1 + \\exp(-(\\mathbf{w}^\\top\\mathbf{x} + b))} \\ge \\tau\\right]'
  },
  knn: {
    title: 'k-NN Weighted Neighborhood Consensus',
    unicode: 'P(y=1|x) = (1/k) Σ_{i∈N_k(x)} 𝕀(yᵢ=1)',
    latex: '\\hat{p}(y=1 \\mid \\mathbf{x}) = \\frac{1}{k}\\sum_{i \\in \\mathcal{N}_k(\\mathbf{x})} \\mathbb{I}(y_i = 1), \\quad d_p(\\mathbf{x}, \\mathbf{x}_i) = \\|\\mathbf{x} - \\mathbf{x}_i\\|_p'
  },
  naive_bayes: {
    title: 'Gaussian Naive Bayes Posterior',
    unicode: 'P(y=c|x) ∝ P(y=c) ∏ⱼ 𝒩(xⱼ | μ_{c,j}, σ²_{c,j})',
    latex: 'P(y=c \\mid \\mathbf{x}) \\propto P(y=c)\\prod_{j=1}^{2} \\frac{1}{\\sqrt{2\\pi\\sigma_{c,j}^2}}\\exp\\!\\left(-\\frac{(x_j - \\mu_{c,j})^2}{2\\sigma_{c,j}^2}\\right)'
  },
  svm_linear: {
    title: 'Primal Soft-Margin Linear SVM',
    unicode: 'min ½‖w‖² + C Σ max(0, 1 − yᵢ(wᵀxᵢ + b))',
    latex: '\\min_{\\mathbf{w}, b} \\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + C\\sum_{i=1}^{n} \\max\\!\\left(0,\\, 1 - y_i(\\mathbf{w}^\\top\\mathbf{x}_i + b)\\right)'
  },
  svm_rbf: {
    title: 'Dual RBF Kernel Decision Surface',
    unicode: 'f(x) = Σ αᵢ yᵢ exp(−γ‖x − xᵢ‖²) + b',
    latex: 'f(\\mathbf{x}) = \\sum_{i \\in \\mathrm{SV}} \\alpha_i y_i \\exp\\!\\left(-\\gamma\\|\\mathbf{x} - \\mathbf{x}_i\\|_2^2\\right) + b'
  },
  decision_tree: {
    title: 'CART Recursive Gini Reduction',
    unicode: 'ΔGini(t, s) = Gini(t) − (n_L/n)Gini(t_L) − (n_R/n)Gini(t_R)',
    latex: '\\Delta \\operatorname{Gini}(t, s) = \\operatorname{Gini}(t) - \\frac{n_L}{n}\\operatorname{Gini}(t_L) - \\frac{n_R}{n}\\operatorname{Gini}(t_R)'
  },
  random_forest: {
    title: 'Bagged Ensemble Averaging',
    unicode: 'f̂_RF(x) = (1/B) Σ_{b=1}^B T_b(x; Θ_b)',
    latex: '\\hat{f}_{\\mathrm{RF}}(\\mathbf{x}) = \\frac{1}{B}\\sum_{b=1}^{B} T_b(\\mathbf{x}; \\Theta_b), \\quad m_{\\mathrm{try}} = \\lfloor\\sqrt{p}\\rfloor'
  },
  pca: {
    title: 'Covariance Eigendecomposition',
    unicode: 'Σ vₖ = λₖ vₖ,  Z = (X − μ) V_k',
    latex: '\\boldsymbol{\\Sigma}\\mathbf{v}_k = \\lambda_k\\mathbf{v}_k, \\quad \\mathbf{Z} = (\\mathbf{X} - \\bar{\\mathbf{x}})\\mathbf{V}_k'
  },
  kmeans: {
    title: 'Lloyd WCSS Minimization',
    unicode: 'μₖ ← (1/|C_k|) Σ_{x∈C_k} x,  argmin Σ‖x − μₖ‖²',
    latex: '\\min_{\\{C_k\\}} \\sum_{k=1}^{K}\\sum_{\\mathbf{x} \\in C_k} \\|\\mathbf{x} - \\boldsymbol{\\mu}_k\\|_2^2, \\quad \\boldsymbol{\\mu}_k = \\frac{1}{|C_k|}\\sum_{\\mathbf{x} \\in C_k}\\mathbf{x}'
  },
  manifold: {
    title: 'Isomap Graph Geodesic Distance',
    unicode: 'd_G(i, j) = min_{π} Σ_{(u,v)∈π} ‖x_u − x_v‖₂',
    latex: 'd_G(i, j) = \\min_{\\pi \\in \\mathcal{P}_{i \\to j}} \\sum_{(u,v) \\in \\pi} \\|\\mathbf{x}_u - \\mathbf{x}_v\\|_2'
  },
  nms: {
    title: 'Intersection-over-Union Suppression',
    unicode: 'IoU(A, B) = |A ∩ B| / (|A| + |B| − |A ∩ B|)',
    latex: '\\operatorname{IoU}(A, B) = \\frac{|A \\cap B|}{|A| + |B| - |A \\cap B|}'
  }
};

export const QUIZ_QUESTIONS: QuizItem[] = [
  { id: 1, group: 'Foundations', question: 'Why add a regularization term λΩ(θ) to empirical loss?', options: ['Limit parameter variance and curb overfitting', 'Eliminate the need for validation sets', 'Guarantee 100% training accuracy'], correctIndex: 0, explanation: 'Regularization penalizes excessive parameter magnitudes, trading slight bias for lower variance.' },
  { id: 2, group: 'Foundations', question: 'Cosine similarity between two orthogonal vectors (u·v = 0) equals:', options: ['0.0', '1.0', '−1.0'], correctIndex: 0, explanation: 'cos(90°) = 0 when the dot product vanishes.' },
  { id: 3, group: 'Foundations', question: 'In TF-IDF, a token appearing in nearly every document receives:', options: ['A lower IDF weight', 'A higher IDF weight', 'Infinite term frequency'], correctIndex: 0, explanation: 'log((N+1)/(df+1)) shrinks toward zero as document frequency df approaches N.' },
  { id: 4, group: 'Foundations', question: 'Fitting StandardScaler inside a Scikit-learn Pipeline prevents:', options: ['Test-set distribution leakage', 'Feature standardization', 'Cross-validation splitting'], correctIndex: 0, explanation: 'Only training-fold statistics μ and σ are computed during fit().' },
  { id: 5, group: 'Foundations', question: 'Before scraping public web sources for an ML corpus, verify:', options: ['Access terms, rate limits & PII compliance', 'That ground-truth labels are erased', 'That timestamps are shuffled'], correctIndex: 0, explanation: 'Ethical acquisition enforces robots/ToS compliance, throttling, and privacy redaction.' },
  { id: 6, group: 'Foundations', question: 'Z-score standardization z = (x − μ)/σ yields transformed features with:', options: ['Mean 0 and standard deviation 1', 'Values strictly bounded in [0, 1]', 'Zero covariance'], correctIndex: 0, explanation: 'Subtracting μ centers at zero; dividing by σ sets unit scale.' },
  { id: 7, group: 'Foundations', question: 'Log-returns ln(P_t / P_{t−1}) are favored over raw prices because:', options: ['They are time-additive and closer to stationary', 'Asset prices never fluctuate', 'Sample variance becomes zero'], correctIndex: 0, explanation: 'Multi-period log returns sum cleanly and stabilize trending price levels.' },
  { id: 8, group: 'Foundations', question: 'Near-perfect training accuracy paired with poor CV accuracy signals:', options: ['Overfitting (high variance)', 'Underfitting (high bias)', 'Zero irreducible noise'], correctIndex: 0, explanation: 'A large train–validation gap means the model memorized training noise.' },

  { id: 9, group: 'Supervised', question: 'Increasing k in k-Nearest Neighbors generally:', options: ['Smooths the decision boundary', 'Produces jagged isolated islands', 'Removes distance scaling sensitivity'], correctIndex: 0, explanation: 'Averaging over larger neighborhoods lowers variance and smooths boundaries.' },
  { id: 10, group: 'Supervised', question: 'The L1 (Manhattan) distance between (1, 2) and (4, 6) equals:', options: ['7', '5', '12'], correctIndex: 0, explanation: '|4−1| + |6−2| = 3 + 4 = 7 (whereas Euclidean is 5).' },
  { id: 11, group: 'Supervised', question: 'Naive Bayes assumes input features are:', options: ['Conditionally independent given the class label', 'Linearly collinear', 'Uniformly distributed'], correctIndex: 0, explanation: 'Conditional independence factorizes P(x|y) into a product over features.' },
  { id: 12, group: 'Supervised', question: 'Ordinary Least Squares minimizes:', options: ['The sum of squared residuals', 'The hinge margin width', 'Cluster inertia'], correctIndex: 0, explanation: 'OLS solves argmin ||y − Xθ||₂².' },
  { id: 13, group: 'Supervised', question: 'Logistic sigmoid σ(0) equals:', options: ['0.50', '0.00', '1.00'], correctIndex: 0, explanation: '1 / (1 + e⁰) = 1 / 2 = 0.50.' },
  { id: 14, group: 'Supervised', question: 'Lowering classification threshold τ from 0.50 to 0.25 typically:', options: ['Increases recall and lowers precision', 'Decreases recall', 'Changes the fitted weights w'], correctIndex: 0, explanation: 'Predicting positive more aggressively catches more true positives (higher recall).' },
  { id: 15, group: 'Supervised', question: 'In soft-margin SVM, setting penalty C extremely large risks:', options: ['Narrowing the margin and overfitting outliers', 'Eliminating all support vectors', 'Zeroing model weights'], correctIndex: 0, explanation: 'High C heavily penalizes slack violations ξᵢ, shrinking margin tolerance.' },
  { id: 16, group: 'Supervised', question: 'The RBF kernel K(x, z) = exp(−γ||x − z||²) computes:', options: ['Inner products in a lifted infinite-dimensional space', 'Cluster centroids', 'Tree Gini impurity'], correctIndex: 0, explanation: 'Mercer’s theorem guarantees the Gaussian kernel corresponds to a Hilbert-space inner product.' },
  { id: 17, group: 'Supervised', question: 'Gini impurity of a balanced 50% / 50% binary node equals:', options: ['0.50', '0.00', '1.00'], correctIndex: 0, explanation: '1 − (0.5² + 0.5²) = 1 − 0.5 = 0.50.' },
  { id: 18, group: 'Supervised', question: 'Information Gain at a Decision Tree split is defined as:', options: ['Parent impurity minus weighted child impurity', 'Child impurity alone', 'Total leaf depth'], correctIndex: 0, explanation: 'CART maximizes ΔI = I(parent) − Σ (n_child/n_parent) I(child).' },
  { id: 19, group: 'Supervised', question: 'Random Forests decorrelate individual trees primarily by:', options: ['Sampling random feature subsets at each split', 'Cloning identical trees', 'Disabling bootstrap sampling'], correctIndex: 0, explanation: 'Feature subsampling (√p) prevents dominant predictors from dictating every tree.' },
  { id: 20, group: 'Supervised', question: 'Expected Out-of-Bag (OOB) fraction omitted from each bootstrap sample is:', options: ['36.8% (≈ e⁻¹)', '90.0%', '5.0%'], correctIndex: 0, explanation: 'As n grows, (1 − 1/n)ⁿ converges to 1/e ≈ 0.3679.' },

  { id: 21, group: 'Unsupervised', question: 'PCA principal directions are eigenvectors of:', options: ['The sample covariance matrix Σ', 'The confusion matrix', 'The identity matrix'], correctIndex: 0, explanation: 'Directions maximizing projection variance satisfy Σv = λv.' },
  { id: 22, group: 'Unsupervised', question: 'Covariance eigenvalues [4.2, 1.5, 0.3] retain what variance in the top 2 PCs?', options: ['95.0%', '70.0%', '50.0%'], correctIndex: 0, explanation: '(4.2 + 1.5) / (4.2 + 1.5 + 0.3) = 5.7 / 6.0 = 95.0%.' },
  { id: 23, group: 'Unsupervised', question: 'Standardizing features before PCA prevents:', options: ['Large-magnitude units from dominating variance', 'Orthogonality of components', 'Sorting eigenvalues'], correctIndex: 0, explanation: 'Without scaling, a feature in millimeters dwarfs one in kilometers.' },
  { id: 24, group: 'Unsupervised', question: 'Isomap estimates intrinsic curved distances using:', options: ['Shortest geodesic paths on a k-NN graph', 'Supervised class labels', 'Linear OLS slopes'], correctIndex: 0, explanation: 'Graph shortest paths trace along the manifold surface rather than cutting across empty space.' },
  { id: 25, group: 'Unsupervised', question: 'Locally Linear Embedding (LLE) preserves:', options: ['Local linear reconstruction weights of neighbors', 'Global Euclidean distances', 'Decision tree thresholds'], correctIndex: 0, explanation: 'LLE fits each point from its k neighbors and reproduces those same weights in low dimensions.' },
  { id: 26, group: 'Unsupervised', question: 'k-Means iteratively minimizes within-cluster sum of squares, called:', options: ['Inertia (WCSS)', 'Binary cross-entropy', 'Precision-Recall AUC'], correctIndex: 0, explanation: 'Inertia = Σₖ Σ_{x∈Cₖ} ||x − μₖ||².' },
  { id: 27, group: 'Unsupervised', question: 'During the update step of Lloyd’s k-Means, each centroid moves to:', options: ['The arithmetic mean of its assigned points', 'The global origin (0, 0)', 'The farthest cluster boundary'], correctIndex: 0, explanation: 'The mean uniquely minimizes squared Euclidean distance within a cluster.' },
  { id: 28, group: 'Unsupervised', question: 'The Silhouette coefficient ranges strictly between:', options: ['[−1, +1]', '[0, 100]', '[−10, +10]'], correctIndex: 0, explanation: '+1 indicates well-separated clusters; negative values imply misassignment.' },

  { id: 29, group: 'Vision', question: 'Face detection differs from face recognition because detection determines:', options: ['Spatial bounding boxes locating faces', 'The specific identity of the person', 'The person’s age bracket'], correctIndex: 0, explanation: 'Detection localizes face vs non-face regions; recognition matches identity.' },
  { id: 30, group: 'Vision', question: 'Non-Maximum Suppression (NMS) merges duplicate boxes using:', options: ['Intersection over Union (IoU)', 'PCA variance ratio', 'Sigmoid log-loss'], correctIndex: 0, explanation: 'Boxes exceeding the IoU overlap threshold with a higher-confidence box are suppressed.' },
  { id: 31, group: 'Vision', question: 'Two boxes with intersection area 60 and union area 140 have IoU:', options: ['0.429', '0.850', '0.120'], correctIndex: 0, explanation: '60 / 140 = 3 / 7 ≈ 0.4286.' },
  { id: 32, group: 'Vision', question: 'For temporal stock price series, the valid cross-validation scheme is:', options: ['Expanding-window TimeSeriesSplit', 'Shuffled random k-fold', 'In-sample training evaluation'], correctIndex: 0, explanation: 'Chronological splits guarantee models only train on past observations.' }
];

export const VIVA_CARDS: VivaCard[] = [
  {
    id: 1,
    category: 'Objective & Convexity',
    question: 'Which models in MATH 461 have convex optimization objectives vs. non-convex objectives?',
    defense: 'OLS, Ridge, Logistic Regression, and Linear/Kernel SVM (dual) are strictly or weakly convex, guaranteeing a global optimum. Decision Trees (greedy CART), k-Means (alternating minimization), and Neural Nets are non-convex and depend on initialization or greedy heuristics.'
  },
  {
    id: 2,
    category: 'Hyperparameter Sensitivity',
    question: 'What happens to bias and variance when you increase k in k-NN, C in SVM, or max_depth in Trees?',
    defense: 'Increasing k in k-NN smooths boundaries (higher bias, lower variance). Increasing C in SVM shrinks margin slack tolerance (lower bias, higher variance). Increasing max_depth in Trees allows finer axis splits (lower bias, higher variance).'
  },
  {
    id: 3,
    category: '3D & 4D Geometry',
    question: 'Why does lifting 2D concentric circles into 3D (x₁, x₂, x₁² + x₂²) make them linearly separable?',
    defense: 'A circle x₁² + x₂² = R² is quadratic in ℝ², so no straight line can separate inside from outside. Adding z = x₁² + x₂² maps radius directly onto height z, allowing a flat 3D hyperplane z = R² to slice the classes cleanly—which is the exact intuition behind kernel methods.'
  },
  {
    id: 4,
    category: 'Data Leakage',
    question: 'Why is scaling before train_test_split considered a critical methodological flaw?',
    defense: 'Computing μ and σ across the full dataset injects test-set extremes and variance into the training transform. Always wrap imputation and scaling inside a Pipeline or fit strictly on training folds inside cross-validation.'
  },
  {
    id: 5,
    category: 'Manifold Learning',
    question: 'Why does PCA fail on a Swiss Roll while Isomap succeeds?',
    defense: 'PCA preserves global Euclidean straight-line variance and projects perpendicular layers on top of each other. Isomap builds a k-NN neighborhood graph and computes Dijkstra shortest-path geodesic distances along the curved sheet before embedding.'
  },
  {
    id: 6,
    category: 'Evaluation & Thresholds',
    question: 'When is Accuracy misleading, and how do you choose threshold τ in Logistic Regression?',
    defense: 'On imbalanced datasets (e.g., 2% fraud), predicting all zeros gives 98% accuracy yet 0% recall. We inspect Precision-Recall, F1, and ROC-AUC, then tune τ based on domain cost (lower τ when false negatives are costly).'
  }
];
