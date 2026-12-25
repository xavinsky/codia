/* ---------- Générateur de code — Workflow ML/DL ---------- */
(function(){
  const state = {
    kind: 'ml',                 // 'ml' | 'dl'
    task: 'classification',     // 'regression' | 'classification' | 'clustering' (clustering: ml only)
    dlArch: 'tabular',          // 'tabular' | 'image' | 'sequence' (dl uniquement)
    hasCategorical: true,       // bool — colonnes catégorielles présentes ; si oui, nominales ET ordinales sont TOUJOURS gérées ensemble (ColumnTransformer), pas de mode "l'un ou l'autre"
    scaling: 'robust',          // 'none' | 'standard' | 'minmax' | 'robust' — défaut ML (robuste aux outliers) ; recalé sur 'minmax' pour le Deep Learning (cf. toggle kind dans wireForm)
    testSize: 0.2,
    stratify: true,
    mlModel: 'logreg_c',
    mlCriterion: 'gini',        // ml uniquement, seulement pour les modèles avec criterionOptions (Tree/Forest) — recalé automatiquement (resetMlCriterion) si le modèle change
    numClasses: 2,               // dl classification : binaire (2) vs multi (>2)
    dlLoss: 'binary_crossentropy', // dl uniquement — recalée automatiquement (resetDlLoss) si task/numClasses change
    metrics: {},                  // rempli par resetMetrics()
    tuning: 'gridsearch',         // ml : 'none' | 'gridsearch' | 'randomsearch'
    earlyStop: true,              // dl
    crossval: true,               // ml
    // ---- Time Series (task === 'timeseries', ml uniquement) ----
    tsModel: 'arima',             // 'arima' | 'sarima' | 'prophet' | 'darts'
    tsFreq: 'D',                  // 'D' (jour) | 'MS' (début de mois) | 'ME' (fin de mois)
    tsSeasonalPeriod: 12,         // S — période saisonnière (sarima/darts)
    tsAutoOrder: true,            // chercher (p,d,q) automatiquement (auto_arima) plutôt qu'un ordre manuel
    tsDiagnostic: true,           // décomposition + test ADF + ACF/PACF
  };
  const INITIAL_STATE = JSON.parse(JSON.stringify(state)); // capture de l'état par défaut, pour le bouton Réinitialiser
  function resetState(){
    Object.assign(state, JSON.parse(JSON.stringify(INITIAL_STATE)));
    resetMetrics();
    renderForm();
    renderCode();
  }

  // ---------- Catalogue des modèles (uniquement ce qui est déjà couvert par le mémo, cf. page Syntaxes) ----------
  // `code` porte toujours, en commentaire, la loss/l'objectif réellement optimisé par le modèle —
  // la plupart des estimateurs sklearn n'exposent PAS de paramètre `loss` modifiable (contrairement
  // à Keras/.compile()) : c'est fixé par la définition mathématique de l'algorithme (ex.
  // LinearRegression = MSE fixe, LogisticRegression = log loss fixe), donc plutôt qu'un faux
  // paramètre, on documente ce qui est minimisé en interne. SEULE exception dans ce catalogue :
  // DecisionTree*/RandomForest*, qui exposent un vrai paramètre `criterion` — cf. CRITERION_REG/
  // CRITERION_CLS ci-dessous, injecté dynamiquement via les tokens {{criterion}}/{{criterionNote}}
  // dans `code` (cf. genModel()/resetMlCriterion()), plutôt que figé comme les autres modèles.
  const CRITERION_REG = [
    {v:'squared_error', label:'Squared Error (MSE) — défaut', note:"minimise l'erreur quadratique (MSE) à chaque split"},
    {v:'friedman_mse', label:'Friedman MSE', note:'minimise une variante de la MSE optimisée pour le boosting (Friedman)'},
    {v:'absolute_error', label:'Absolute Error (MAE)', note:"minimise l'erreur absolue — plus robuste aux outliers, plus lent à calculer"},
    {v:'poisson', label:'Poisson', note:'minimise la déviance de Poisson — adapté à une cible de comptage'},
  ];
  const CRITERION_CLS = [
    {v:'gini', label:'Gini — défaut', note:"minimise l'impureté de Gini à chaque split"},
    {v:'entropy', label:'Entropy', note:"minimise l'entropie (gain d'information) à chaque split"},
    {v:'log_loss', label:'Log Loss', note:'minimise la log loss à chaque split'},
  ];

  const ML_MODELS = {
    regression: [
      {v:'linreg_r', label:'LinearRegression', imp:'from sklearn.linear_model import LinearRegression', code:"# optimise la MSE (erreur quadratique), sans régularisation — non configurable\nmodel = LinearRegression()", grid:'{}  # pas d\'hyperparamètre à tuner pour une régression linéaire simple'},
      {v:'ridge_r', label:'Ridge', imp:'from sklearn.linear_model import Ridge', code:"# optimise la MSE + pénalité L2 — non configurable\nmodel = Ridge(alpha=1.0)", grid:'{"alpha": [0.01, 0.1, 1, 10, 100]}'},
      {v:'lasso_r', label:'Lasso', imp:'from sklearn.linear_model import Lasso', code:"# optimise la MSE + pénalité L1 — non configurable\nmodel = Lasso(alpha=0.1)", grid:'{"alpha": [0.001, 0.01, 0.1, 1, 10]}'},
      {v:'elasticnet_r', label:'ElasticNet', imp:'from sklearn.linear_model import ElasticNet', code:"# optimise la MSE + pénalités L1 et L2 combinées — non configurable\nmodel = ElasticNet(alpha=1.0, l1_ratio=0.5)", grid:'{"alpha": [0.01, 0.1, 1, 10], "l1_ratio": [0.2, 0.5, 0.8]}'},
      {v:'knn_r', label:'KNeighborsRegressor', imp:'from sklearn.neighbors import KNeighborsRegressor', code:"# pas de loss optimisée — moyenne des k voisins les plus proches\nmodel = KNeighborsRegressor(n_neighbors=5)", grid:'{"n_neighbors": [3, 5, 10, 20]}'},
      {v:'svm_r', label:'SVR', imp:'from sklearn.svm import SVR', code:"# optimise la loss epsilon-insensible — non configurable (SVR ; LinearSVR a un param loss)\nmodel = SVR(kernel=\"rbf\", C=1.0)", grid:'{"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto"]}'},
      {v:'tree_r', label:'DecisionTreeRegressor', imp:'from sklearn.tree import DecisionTreeRegressor', code:"# {{criterionNote}}\nmodel = DecisionTreeRegressor({{criterion}}max_depth=5, random_state=42)", grid:'{"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 10]}', criterionOptions: CRITERION_REG},
      {v:'forest_r', label:'RandomForestRegressor', imp:'from sklearn.ensemble import RandomForestRegressor', code:"# ensemble d'arbres, chacun : {{criterionNote}}\nmodel = RandomForestRegressor({{criterion}}n_estimators=200, random_state=42)", grid:'{"n_estimators": [100, 200, 400], "max_depth": [5, 10, None]}', criterionOptions: CRITERION_REG},
    ],
    classification: [
      {v:'logreg_c', label:'LogisticRegression', imp:'from sklearn.linear_model import LogisticRegression', code:"# optimise la log loss (cross-entropy) — non configurable\nmodel = LogisticRegression(max_iter=1000)", grid:'{"C": [0.01, 0.1, 1, 10]}'},
      {v:'knn_c', label:'KNeighborsClassifier', imp:'from sklearn.neighbors import KNeighborsClassifier', code:"# pas de loss optimisée — vote majoritaire des k voisins les plus proches\nmodel = KNeighborsClassifier(n_neighbors=5)", grid:'{"n_neighbors": [3, 5, 10, 20]}'},
      {v:'svm_c', label:'SVC', imp:'from sklearn.svm import SVC', code:"# optimise la hinge loss (marge maximale) — non configurable (SVC ; LinearSVC a un param loss)\nmodel = SVC(kernel=\"rbf\", C=1.0, probability=True)", grid:'{"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto"]}'},
      {v:'tree_c', label:'DecisionTreeClassifier', imp:'from sklearn.tree import DecisionTreeClassifier', code:"# {{criterionNote}}\nmodel = DecisionTreeClassifier({{criterion}}max_depth=5, random_state=42)", grid:'{"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 10]}', criterionOptions: CRITERION_CLS},
      {v:'forest_c', label:'RandomForestClassifier', imp:'from sklearn.ensemble import RandomForestClassifier', code:"# ensemble d'arbres, chacun : {{criterionNote}}\nmodel = RandomForestClassifier({{criterion}}n_estimators=200, random_state=42)", grid:'{"n_estimators": [100, 200, 400], "max_depth": [5, 10, None]}', criterionOptions: CRITERION_CLS},
    ],
    clustering: [
      {v:'kmeans', label:'KMeans', imp:'from sklearn.cluster import KMeans', code:"# minimise l'inertia (somme des distances au carré aux centroïdes) — non configurable\nmodel = KMeans(n_clusters=3, random_state=42)", grid:null},
    ],
    dimreduction: [
      {v:'pca', label:'PCA', imp:'from sklearn.decomposition import PCA', code:"# maximise la variance captée par les composantes — pas de \"loss\" au sens classique\nmodel = PCA(n_components=2)", grid:null},
      {v:'truncated_svd', label:'TruncatedSVD (matrices creuses)', imp:'from sklearn.decomposition import TruncatedSVD', code:"# équivalent PCA SANS centrage — pour matrices creuses (comptage, texte)\nmodel = TruncatedSVD(n_components=2, random_state=42)", grid:null},
    ],
  };

  // sk = nom sklearn (évaluation ML) ; dl = nom de métrique Keras valide dans .compile() (null si pas
  // d'équivalent natif — ex: F1 n'existe pas comme string Keras, cf. genCompile() qui filtre ces cas)
  const METRICS = {
    regression: [
      {v:'r2', label:'R²', sk:'r2_score', dl:null, deflt:true},
      {v:'mae', label:'MAE', sk:'mean_absolute_error', dl:'mae', deflt:true},
      {v:'rmse', label:'RMSE', sk:null, dl:'RootMeanSquaredError', deflt:false},
    ],
    classification: [
      {v:'accuracy', label:'Accuracy', sk:'accuracy_score', dl:'accuracy', deflt:true},
      {v:'precision', label:'Precision', sk:'precision_score', dl:'Precision', deflt:false},
      {v:'recall', label:'Recall', sk:'recall_score', dl:'Recall', deflt:false},
      {v:'f1', label:'F1', sk:'f1_score', dl:null, deflt:true},
      {v:'roc_auc', label:'ROC-AUC', sk:'roc_auc_score', dl:'AUC', deflt:false},
    ],
    clustering: [
      {v:'silhouette', label:'Silhouette Score', sk:'silhouette_score', dl:null, deflt:true},
    ],
    timeseries: [
      {v:'mae', label:'MAE', deflt:true},
      {v:'rmse', label:'RMSE', deflt:true},
      {v:'mape', label:'MAPE', deflt:false},
    ],
  };

  function resetMetrics(){
    state.metrics = {};
    (METRICS[state.task] || []).forEach(m => { state.metrics[m.v] = m.deflt; });
  }
  resetMetrics();

  // Tâches ML non supervisées : pas de target (y), donc pas de split train/test ni de baseline —
  // regroupe clustering et réduction de dimension, qui partagent cette caractéristique.
  function isUnsupervised(){
    return state.task === 'clustering' || state.task === 'dimreduction';
  }

  function currentModelList(){
    return ML_MODELS[state.task] || [];
  }
  function currentModelDef(){
    return currentModelList().find(m => m.v === state.mlModel) || currentModelList()[0];
  }
  function resetMlCriterion(){
    const opts = currentModelDef().criterionOptions;
    if (!opts) return; // modèle sans criterion configurable (la plupart) — rien à recaler
    if (!opts.find(o => o.v === state.mlCriterion)) state.mlCriterion = opts[0].v;
  }

  // ============================================================
  //  Rendu du formulaire (panneau de gauche)
  // ============================================================
  const formEl = document.getElementById('code-form');

  function renderForm(){
    const isClustering = state.task === 'clustering';
    const isDimReduction = state.task === 'dimreduction';
    const isTs = state.task === 'timeseries';
    const isDl = state.kind === 'dl';
    const dlTabular = isDl && state.dlArch === 'tabular';
    const showDataPrepDetail = !isDl || dlTabular; // image/séquence : prétraitement spécifique, pas les mêmes options

    formEl.innerHTML = `
      <div class="code-form-top">
        <button type="button" id="code-reset-btn" class="code-reset-btn" title="Revenir à la configuration par défaut">↺ Réinitialiser</button>
      </div>

      <div class="code-form-group">
        <span class="code-form-label">Type de projet</span>
        <div class="code-kind-toggle">
          <button type="button" data-act="kind" data-val="ml" class="${!isDl ? 'active' : ''}">Machine Learning</button>
          <button type="button" data-act="kind" data-val="dl" class="${isDl ? 'active' : ''}">Deep Learning</button>
        </div>
      </div>

      <div class="code-form-group">
        <span class="code-form-label">Tâche</span>
        <div class="code-form-row"><label><input type="radio" name="task" value="regression" ${state.task==='regression'?'checked':''}> Régression</label></div>
        ${!isDl ? `<div class="code-form-row"><label><input type="radio" name="task" value="timeseries" ${isTs?'checked':''}> Time Series</label></div>` : ''}
        <div class="code-form-row"><label><input type="radio" name="task" value="classification" ${state.task==='classification'?'checked':''}> Classification</label></div>
        ${!isDl ? `<div class="code-form-row"><label><input type="radio" name="task" value="clustering" ${isClustering?'checked':''}> Clustering</label></div>` : ''}
        ${!isDl ? `<div class="code-form-row"><label><input type="radio" name="task" value="dimreduction" ${isDimReduction?'checked':''}> Réduction de dimension</label></div>` : ''}
      </div>

      ${isDl ? `
      <div class="code-form-group">
        <span class="code-form-label">Type de donnée</span>
        <select data-act="dlArch">
          <option value="tabular" ${state.dlArch==='tabular'?'selected':''}>Tabulaire (Dense)</option>
          <option value="image" ${state.dlArch==='image'?'selected':''}>Image (CNN)</option>
          <option value="sequence" ${state.dlArch==='sequence'?'selected':''}>Séquence (RNN/LSTM)</option>
        </select>
      </div>` : ''}

      ${(isDl && state.task==='classification') ? `
      <div class="code-form-group">
        <span class="code-form-label">Nombre de classes</span>
        <select data-act="numClasses">
          <option value="2" ${state.numClasses===2?'selected':''}>2 (binaire)</option>
          <option value="3" ${state.numClasses===3?'selected':''}>3 ou plus (multi-classes)</option>
        </select>
      </div>` : ''}

      ${isDl ? (() => { resetDlLoss(); return `
      <div class="code-form-group">
        <span class="code-form-label">Loss</span>
        <select data-act="dlLoss">
          ${dlLossOptions().map(o => `<option value="${o.v}" ${state.dlLoss===o.v?'selected':''}>${o.label}</option>`).join('')}
        </select>
      </div>`; })() : ''}

      <div class="code-form-divider"></div>

      ${isTs ? `
      <div class="code-form-group">
        <span class="code-form-label">Fréquence de la série</span>
        <select data-act="tsFreq">
          <option value="D" ${state.tsFreq==='D'?'selected':''}>Jour (D)</option>
          <option value="MS" ${state.tsFreq==='MS'?'selected':''}>Mois — début (MS)</option>
          <option value="ME" ${state.tsFreq==='ME'?'selected':''}>Mois — fin (ME)</option>
        </select>
      </div>` : ''}

      ${isTs ? `
      <div class="code-form-group">
        <span class="code-form-label">Valeurs manquantes</span>
        <div class="code-form-row"><label><input type="checkbox" data-act="tsDiagnostic" ${state.tsDiagnostic?'checked':''}> Diagnostic (décomposition, test ADF, ACF/PACF)</label></div>
      </div>` : ''}

      ${(isTs || showDataPrepDetail) ? `
      <div class="code-form-group">
        <span class="code-form-label">Colonnes catégorielles &amp; scaling${isTs ? ' (exogènes)' : ''}</span>
        <div class="code-form-row" style="margin-bottom:10px;">
          <label><input type="checkbox" data-act="hasCategorical" ${state.hasCategorical?'checked':''}> Colonnes catégorielles présentes</label>
        </div>
        <div class="code-form-row">
          <label style="display:block; opacity:.75; margin-bottom:4px; padding:0;">Feature Scaling</label>
          <select data-act="scaling">
            <option value="none" ${state.scaling==='none'?'selected':''}>Aucun</option>
            <option value="standard" ${state.scaling==='standard'?'selected':''}>StandardScaler</option>
            <option value="minmax" ${state.scaling==='minmax'?'selected':''}>MinMaxScaler</option>
            <option value="robust" ${state.scaling==='robust'?'selected':''}>RobustScaler</option>
          </select>
        </div>
      </div>` : ''}

      ${(isTs || !isUnsupervised()) ? `
      <div class="code-form-group">
        <span class="code-form-label">Split ${isUnsupervised() ? '' : (isDl ? 'train / validation' : 'train / test')}</span>
        ${isTs ? `
        <div class="code-form-row">
          <label style="display:block; opacity:.75; margin-bottom:4px; padding:0;">Taille du jeu de test (${Math.round(state.testSize*100)}%)</label>
          <input type="number" data-act="testSize" min="0.1" max="0.5" step="0.05" value="${state.testSize}">
        </div>
        ` : `
        <div class="code-form-row" style="margin-bottom:8px;">
          <label style="display:block; opacity:.75; margin-bottom:4px; padding:0;">Taille du jeu de ${isDl?'validation':'test'} (${Math.round(state.testSize*100)}%)</label>
          <input type="number" data-act="testSize" min="0.1" max="0.5" step="0.05" value="${state.testSize}">
        </div>
        ${state.task==='classification' ? `<div class="code-form-row"><label><input type="checkbox" data-act="stratify" ${state.stratify?'checked':''}> Stratify (préserver les proportions de classes)</label></div>` : ''}
        `}
      </div>` : ''}

      <div class="code-form-divider"></div>

      ${isTs ? `
      <div class="code-form-group">
        <span class="code-form-label">Modèle</span>
        <select data-act="tsModel">
          <option value="arima" ${state.tsModel==='arima'?'selected':''}>ARIMA (statsmodels)</option>
          <option value="sarima" ${state.tsModel==='sarima'?'selected':''}>SARIMA — saisonnalité (statsmodels)</option>
          <option value="prophet" ${state.tsModel==='prophet'?'selected':''}>Facebook Prophet</option>
          <option value="darts" ${state.tsModel==='darts'?'selected':''}>darts — AutoARIMA</option>
        </select>
        ${(state.tsModel==='arima' || state.tsModel==='sarima') ? `<div class="code-form-row" style="margin-top:8px;"><label><input type="checkbox" data-act="tsAutoOrder" ${state.tsAutoOrder?'checked':''}> Chercher l'ordre automatiquement (auto_arima)</label></div>` : ''}
        ${(state.tsModel==='sarima' || state.tsModel==='darts') ? `
        <div class="code-form-row" style="margin-top:8px;">
          <label style="display:block; opacity:.75; margin-bottom:4px; padding:0;">Période saisonnière (S)</label>
          <input type="number" data-act="tsSeasonalPeriod" min="2" step="1" value="${state.tsSeasonalPeriod}">
        </div>` : ''}
      </div>` : !isDl ? `
      <div class="code-form-group">
        <span class="code-form-label">Modèle</span>
        <select data-act="mlModel">
          ${currentModelList().map(m => `<option value="${m.v}" ${state.mlModel===m.v?'selected':''}>${m.label}</option>`).join('')}
        </select>
      </div>
      ${currentModelDef().criterionOptions ? (() => { resetMlCriterion(); return `
      <div class="code-form-group">
        <span class="code-form-label">Critère de split (criterion)</span>
        <select data-act="mlCriterion">
          ${currentModelDef().criterionOptions.map(o => `<option value="${o.v}" ${state.mlCriterion===o.v?'selected':''}>${o.label}</option>`).join('')}
        </select>
      </div>`; })() : ''}` : ''}

      <div class="code-form-divider"></div>

      ${isClustering ? `
      <div class="code-form-group">
        <span class="code-form-label">Métriques</span>
        <div class="code-form-row"><label><input type="checkbox" data-act="metric" data-metric="silhouette" ${state.metrics.silhouette?'checked':''}> Silhouette Score</label></div>
      </div>
      <div class="code-form-divider"></div>` : isDimReduction ? '' : `
      <div class="code-form-group">
        <span class="code-form-label">Métriques ${isDl ? '(compile + évaluation)' : "d'évaluation"}</span>
        ${(METRICS[state.task]||[]).map(m => `<div class="code-form-row"><label><input type="checkbox" data-act="metric" data-metric="${m.v}" ${state.metrics[m.v]?'checked':''}> ${m.label}</label></div>`).join('')}
      </div>
      <div class="code-form-divider"></div>`}

      ${(!isTs && !isDimReduction) ? `
      <div class="code-form-group">
        <span class="code-form-label">Tuning &amp; vérification</span>
        ${!isDl ? `
        <div class="code-form-row" style="margin-bottom:8px;">
          <label style="display:block; opacity:.75; margin-bottom:4px; padding:0;">Recherche d'hyperparamètres</label>
          <select data-act="tuning">
            <option value="none" ${state.tuning==='none'?'selected':''}>Aucune</option>
            <option value="gridsearch" ${state.tuning==='gridsearch'?'selected':''}>GridSearchCV</option>
            <option value="randomsearch" ${state.tuning==='randomsearch'?'selected':''}>RandomizedSearchCV</option>
          </select>
        </div>
        ${!isClustering ? `<div class="code-form-row"><label><input type="checkbox" data-act="crossval" ${state.crossval?'checked':''}> Cross-validation (cross_validate, cv=5)</label></div>` : ''}
        ` : `
        <div class="code-form-row"><label><input type="checkbox" data-act="earlyStop" ${state.earlyStop?'checked':''}> Early Stopping (+ jeu de validation)</label></div>
        `}
      </div>` : ''}
    `;

    wireForm();
  }

  function wireForm(){
    const resetBtn = formEl.querySelector('#code-reset-btn');
    if (resetBtn) resetBtn.addEventListener('click', resetState);
    formEl.querySelectorAll('[data-act="kind"]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.kind = btn.dataset.val;
        if (state.kind === 'dl' && (state.task === 'clustering' || state.task === 'dimreduction' || state.task === 'timeseries')) state.task = 'classification';
        if (state.kind === 'ml') state.dlArch = 'tabular';
        // RobustScaler par défaut en ML (robuste aux outliers) ; MinMaxScaler en DL (entrées bornées,
        // cohérent avec la normalisation [0,1] déjà utilisée pour les images — meilleure stabilité du
        // gradient qu'un RobustScaler dont l'échelle de sortie n'est pas bornée).
        state.scaling = state.kind === 'dl' ? 'minmax' : 'robust';
        resetMetrics();
        renderForm();
        renderCode();
      });
    });
    formEl.querySelectorAll('input[name="task"]').forEach(r => {
      r.addEventListener('change', () => {
        state.task = r.value;
        // recale le modèle ML sélectionné sur la liste de la nouvelle tâche
        const list = currentModelList();
        if (list.length && !list.find(m => m.v === state.mlModel)) state.mlModel = list[0].v;
        resetMetrics();
        renderForm();
        renderCode();
      });
    });
    const bindSelect = (sel, key, parse) => {
      const el = formEl.querySelector(sel);
      if (!el) return;
      el.addEventListener('change', () => {
        state[key] = parse ? parse(el.value) : el.value;
        renderForm();
        renderCode();
      });
    };
    bindSelect('[data-act="dlArch"]', 'dlArch');
    bindSelect('[data-act="numClasses"]', 'numClasses', v => parseInt(v, 10));
    bindSelect('[data-act="dlLoss"]', 'dlLoss');
    bindSelect('[data-act="scaling"]', 'scaling');
    bindSelect('[data-act="mlModel"]', 'mlModel');
    bindSelect('[data-act="mlCriterion"]', 'mlCriterion');
    bindSelect('[data-act="tuning"]', 'tuning');
    bindSelect('[data-act="tsFreq"]', 'tsFreq');
    bindSelect('[data-act="tsSeasonalPeriod"]', 'tsSeasonalPeriod', v => parseInt(v, 10));
    const tsModelEl = formEl.querySelector('[data-act="tsModel"]');
    if (tsModelEl) tsModelEl.addEventListener('change', () => {
      state.tsModel = tsModelEl.value;
      renderForm(); // le choix du modèle TS dévoile/masque d'autres champs (ordre auto, saisonnalité)
      renderCode();
    });
    const testSizeEl = formEl.querySelector('[data-act="testSize"]');
    if (testSizeEl) testSizeEl.addEventListener('input', () => {
      const v = parseFloat(testSizeEl.value);
      if (!isNaN(v)) { state.testSize = v; renderCode(); }
    });
    const bindCheckbox = (sel, key) => {
      const el = formEl.querySelector(sel);
      if (!el) return;
      el.addEventListener('change', () => { state[key] = el.checked; renderCode(); });
    };
    bindCheckbox('[data-act="hasCategorical"]', 'hasCategorical');
    bindCheckbox('[data-act="stratify"]', 'stratify');
    bindCheckbox('[data-act="crossval"]', 'crossval');
    bindCheckbox('[data-act="earlyStop"]', 'earlyStop');
    bindCheckbox('[data-act="tsDiagnostic"]', 'tsDiagnostic');
    const tsAutoOrderEl = formEl.querySelector('[data-act="tsAutoOrder"]');
    if (tsAutoOrderEl) tsAutoOrderEl.addEventListener('change', () => {
      state.tsAutoOrder = tsAutoOrderEl.checked;
      renderCode();
    });
    formEl.querySelectorAll('[data-act="metric"]').forEach(el => {
      el.addEventListener('change', () => {
        state.metrics[el.dataset.metric] = el.checked;
        renderCode();
      });
    });
  }

  // ============================================================
  //  Génération du code Python (panneau de droite)
  // ============================================================
  function checkedMetrics(){
    return (METRICS[state.task] || []).filter(m => state.metrics[m.v]);
  }

  // Retourne {title, body} ou null si vide — la numérotation ("1 · ...", "2 · ...") est appliquée
  // APRÈS filtrage des sections vides (cf. renderCode), pour rester continue même quand une étape
  // est masquée par la config courante (ex: pas de "Entraîner" séparé si GridSearchCV a déjà fitté).
  function section(title, body){
    if (!body || !body.trim()) return null;
    return {title, body: body.trim()};
  }

  function genHeader(){
    const taskLabel = {regression:'Régression', classification:'Classification', clustering:'Clustering', dimreduction:'Réduction de dimension', timeseries:'Time Series'}[state.task];
    return `# ============================================================\n#  WORKFLOW ${state.kind==='ml'?'MACHINE LEARNING':'DEEP LEARNING'}\n#  Tâche : ${taskLabel}${state.kind==='dl' ? ' — données ' + {tabular:'tabulaires', image:'images', sequence:'séquences'}[state.dlArch] : ''}\n# ============================================================\n`;
  }

  // Chaque fonction gen* écrit ses imports EN LIGNE, juste avant leur premier usage (style "cellule de
  // notebook", cohérent avec le reste du mémo) — mais un script final se lit mieux avec tous les
  // imports groupés en haut. Plutôt que de retoucher chaque fonction, on les extrait ici après coup :
  // repère toute ligne `import ...`/`from ... import ...`, la sort du corps du texte, la déduplique,
  // et renvoie le tout prêt à recomposer (imports groupés + corps nettoyé).
  function extractImports(text){
    const seen = new Set();
    const imports = [];
    const rest = text.split('\n').filter(line => {
      const trimmed = line.trim();
      if (/^(import\s+\S|from\s+\S+\s+import\s+)/.test(trimmed)){
        if (!seen.has(trimmed)){ seen.add(trimmed); imports.push(trimmed); }
        return false;
      }
      return true;
    }).join('\n')
      .replace(/\n{3,}/g, '\n\n'); // effondre les trous laissés par les imports retirés
    return {imports, rest};
  }

  // Versions stables les plus récentes au 17/08/2026 (vérifiées sur PyPI) — à mettre à jour si le
  // mémo est retouché plus tard, ces numéros deviennent obsolètes avec le temps comme toute version figée.
  const PACKAGE_VERSIONS = {
    pandas: {pkg:'pandas', version:'3.0.5'},
    numpy: {pkg:'numpy', version:'2.5.2'},
    sklearn: {pkg:'scikit-learn', version:'1.9.0'},
    matplotlib: {pkg:'matplotlib', version:'3.11.1'},
    keras: {pkg:'keras', version:'3.15.1'},
    tensorflow: {pkg:'tensorflow', version:'2.21.0'},
    statsmodels: {pkg:'statsmodels', version:'0.14.6'},
    pmdarima: {pkg:'pmdarima', version:'2.1.1'},
    prophet: {pkg:'prophet', version:'1.4.0'},
    darts: {pkg:'darts', version:'0.46.1'},
  };

  // Construit le contenu d'un vrai requirements.txt (texte brut, pas du Python — vit dans son
  // propre panneau à part, cf. #code-output-requirements/-usage) à partir des imports réellement
  // utilisés dans le script — seuls les paquets tiers y figurent (pickle/math sont dans la
  // bibliothèque standard, jamais listés).
  function genRequirementsBlock(importLines){
    const seen = new Set();
    const pkgs = [];
    importLines.forEach(line => {
      const m = line.trim().match(/^(?:from|import)\s+([A-Za-z0-9_]+)/);
      const info = m && PACKAGE_VERSIONS[m[1]];
      if (info && !seen.has(info.pkg)){ seen.add(info.pkg); pkgs.push(info); }
    });
    if (!pkgs.length) return '# aucune dépendance tierce (bibliothèque standard uniquement)';
    pkgs.sort((a, b) => a.pkg.localeCompare(b.pkg));
    return pkgs.map(p => `${p.pkg}==${p.version}`).join('\n');
  }

  function genLoad(){
    if (state.task === 'timeseries'){
      return `# Charger la série temporelle, indexée par date\nimport pandas as pd\n\n# TODO : chemin du fichier + nom de la colonne date\ndf = pd.read_csv("data.csv", parse_dates=["date"], index_col="date")\n# TODO : une seule colonne "value" à prédire dans ce squelette — adapter le nom`;
    }
    if (state.kind === 'dl' && state.dlArch === 'image'){
      return `import tensorflow as tf\n\n# Depuis un dossier organisé en sous-dossiers par classe (image_dataset_from_directory)\n# TODO : chemins des dossiers train/val + dimensions des images\ntrain_ds = tf.keras.utils.image_dataset_from_directory(\n    "data/train", image_size=(64, 64), batch_size=32,\n)\n# Même logique pour le jeu de validation\nval_ds = tf.keras.utils.image_dataset_from_directory(\n    "data/val", image_size=(64, 64), batch_size=32,\n)`;
    }
    if (state.kind === 'dl' && state.dlArch === 'sequence'){
      return `# Charger les données brutes (série continue, avant fenêtrage)\nimport pandas as pd\nimport numpy as np\n\n# TODO : chemin du fichier\ndf = pd.read_csv("data.csv")\n# TODO : fenêtrage à faire ici — transformer la série en paires (séquence, cible)\n# cf. Syntaxes ▸ Fenêtrage — transformer une série en séquences\n# X.shape attendu : (n_séquences, n_observations, n_features)`;
    }
    // Charger seulement — Explorer/Nettoyer sont deux sections À PART (genExploreSection()/
    // genCleanSection() ci-dessous), qui reprennent chacune une vraie étape numérotée de
    // Workflow ML ▸ Data Preparation (cf. ml-lifecycle côté mémo, groupe Modélisation), au lieu
    // d'être noyées ici avec le chargement.
    return `# Charger le dataset\nimport pandas as pd\n\n# TODO : chemin du fichier\ndf = pd.read_csv("data.csv")`;
  }

  // ---------- Explorer (Workflow ML ▸ étape 1) — diagnostics purs, aucune mutation ----------
  // Même triplet que le mémo (ml-lifecycle ▸ wf0-explorer) : NaN, doublons, équilibre des classes —
  // sur df ENTIER (target encore dedans), avant toute séparation X/y ou nettoyage.
  function genExploreSection(){
    if (state.task === 'timeseries') return ''; // pas de notion de ligne/classe ici (cf. genTsFreqSection)
    if (state.kind === 'dl' && state.dlArch !== 'tabular') return ''; // pas de dataframe tabulaire
    let out = `# Valeurs manquantes, types de colonnes et doublons — à vérifier avant de choisir\n# un traitement (une date/un nombre stocké en texte apparaît en dtype object)\nprint(df.isnull().sum())\nprint(df.dtypes)\nprint(df.duplicated().sum())`;
    if (state.task === 'classification'){
      out += `\n\n# Équilibre des classes — informe le choix de stratify= au split (plus bas)\n# TODO : nom de la colonne target\nprint(df["target"].value_counts())`;
    }
    return out;
  }

  // ---------- Nettoyer (Workflow ML ▸ étape 2) — mutations SAFE avant le split (aucun .fit()) ----------
  // Doublons (aucun cas où les garder est correct, donc suppression inconditionnelle) + outliers
  // (PAS toujours une erreur, cf. avertissement ml-lifecycle ▸ wf0-nettoyer — donc pas de bornes
  // devinées à l'avance, liste de colonnes # TODO comme pour les valeurs manquantes, cf. §6 doc).
  // Termine par la séparation X/y : mécanique, pas une étape à part dans le workflow enseigné.
  function genCleanSection(){
    if (state.task === 'timeseries') return '';
    if (state.kind === 'dl' && state.dlArch !== 'tabular') return '';
    let out = `# Doublons — sans risque à supprimer (aucune info perdue)\ndf = df.drop_duplicates()\n\n`;
    out += `# TODO : colonnes à examiner pour des outliers — PAS toujours une erreur (observation\n# rare, feature en soi...), à traiter au cas par cas plutôt qu'en systématique\ncols_outliers = []\nif cols_outliers:\n    print(df[cols_outliers].describe())\n    # TODO : ajuste les bornes ci-dessous une fois les stats ci-dessus inspectées\n    mask = df[cols_outliers].apply(\n        lambda s: s.between(s.quantile(0.01), s.quantile(0.99))\n    ).all(axis=1)\n    df = df[mask].reset_index(drop=True)\n\n`;
    if (isUnsupervised()){
      out += `# Pas de target (non supervisé) : on garde tout le dataframe comme features\nX = df.copy()`;
    } else {
      out += `# Séparer les features (X) de la target (y)\n# TODO : nom de la colonne target\nX = df.drop(columns=["target"])\ny = df["target"]`;
    }
    return out;
  }

  // ---------- Conversion de types (Workflow ML ▸ Preprocessing, tout début) — stateless (aucun
  // .fit()), donc appliquée indépendamment à chaque frame (pas de distinction fit/apply comme pour
  // l'imputation/le scaling ci-dessous). Placée APRÈS le split (cf. renderCode()) pour rester dans
  // l'esprit "Explorer diagnostique, Preprocessing convertit" enseigné par ml-lifecycle — une date
  // ou un nombre stocké en texte (dtype object) doit être converti AVANT le ColumnTransformer,
  // sinon il finit dans la branche catégorielle (OneHotEncoder) au lieu d'être exploité comme une
  // vraie date/un vrai nombre (cf. wf1-preprocessing/wf2-preprocessing côté mémo).
  function genTypesSection(){
    if (state.task === 'timeseries') return ''; // déjà indexée par date via parse_dates (genLoad) — pas de colonne texte à convertir ici
    if (state.kind === 'dl' && state.dlArch !== 'tabular') return '';
    const second = isUnsupervised() ? null : secondSplitFrame();
    let out = `# TODO : colonnes date stockées en texte (dtype object) — décomposées en features\n# numériques, un modèle ne comprend pas un datetime brut\ncols_dates = []\n\n`;
    out += `def expand_dates(df, cols):\n    for col in cols:\n        df[col] = pd.to_datetime(df[col])\n        df[col + "_year"] = df[col].dt.year\n        df[col + "_month"] = df[col].dt.month\n        df[col + "_dayofweek"] = df[col].dt.dayofweek\n        df = df.drop(columns=[col])\n    return df\n\n`;
    if (second){
      out += `if cols_dates:\n    X_train = expand_dates(X_train, cols_dates)\n    ${second.X} = expand_dates(${second.X}, cols_dates)\n\n`;
    } else {
      out += `if cols_dates:\n    X = expand_dates(X, cols_dates)\n\n`;
    }
    out += `# TODO : colonnes numériques écrites en texte (ex: "1 200", "3,5") — converties sans\n# planter sur ce qui ne parse pas (deviennent NaN, traité ensuite comme valeur manquante)\ncols_text_numbers = []\n`;
    if (second){
      out += `if cols_text_numbers:\n    X_train[cols_text_numbers] = X_train[cols_text_numbers].apply(\n        lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce")\n    )\n    ${second.X}[cols_text_numbers] = ${second.X}[cols_text_numbers].apply(\n        lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce")\n    )`;
    } else {
      out += `if cols_text_numbers:\n    X[cols_text_numbers] = X[cols_text_numbers].apply(\n        lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce")\n    )`;
    }
    return out;
  }

  // Bloc "valeurs manquantes" partagé par toutes les tâches (ML/DL tabulaire ET Time Series, cf.
  // genTsMissingSection()) — même logique de préparation des colonnes partout : ne rien présumer, tester via
  // une vraie commande (isna().sum()), puis traiter PAR COLONNE (jamais une stratégie globale
  // unique). `fitFrame` : variable sur laquelle les stats (moyenne/médiane) sont CALCULÉES ('X_train'
  // en ML/DL split, 'train' en Time Series, 'X' si pas de split — clustering/dimreduction).
  // `applyFrame` (optionnel) : second frame ('X_test'/'X_val'/'test') qui reçoit les MÊMES stats via
  // fillna, jamais recalculées dessus — sinon la distribution de test fuiterait dans l'imputation du
  // train (cf. Workflow ML ▸ Séparer train/test, "le split doit précéder le fit du scaler/encoder").
  // `dropTargetFit`/`dropTargetApply` : variable target à aligner sur le même masque de lignes que
  // son frame lors d'un dropna (safe par frame — contrairement à mean/median, dropna n'utilise
  // aucune statistique partagée entre train et test).
  function genMissingValuesPrep(fitFrame, applyFrame, dropTargetFit, dropTargetApply){
    const out = [];
    out.push(`# Combien de valeurs manquantes, et dans quelles colonnes ?\n# À vérifier avant de choisir un traitement\nprint(${fitFrame}.isna().sum())`);

    const fitDropAssign = dropTargetFit ? `${fitFrame}, ${dropTargetFit} = ${fitFrame}[mask], ${dropTargetFit}[mask]` : `${fitFrame} = ${fitFrame}[mask]`;
    let dropBlock = `# TODO : colonnes où il vaut mieux supprimer les lignes que les imputer\n# (peu de lignes concernées, valeur manquante = erreur de collecte)\ncols_dropna = []\nif cols_dropna:\n    mask = ${fitFrame}[cols_dropna].notna().all(axis=1)\n    ${fitDropAssign}`;
    if (applyFrame){
      const applyDropAssign = dropTargetApply ? `${applyFrame}, ${dropTargetApply} = ${applyFrame}[mask], ${dropTargetApply}[mask]` : `${applyFrame} = ${applyFrame}[mask]`;
      dropBlock += `\n    mask = ${applyFrame}[cols_dropna].notna().all(axis=1)\n    ${applyDropAssign}`;
    }
    out.push(dropBlock);

    [['mean', "la moyenne (distribution ~symétrique, peu d'outliers)"], ['median', 'la médiane (distribution asymétrique / outliers)']].forEach(([strategy, label]) => {
      let block = `# TODO : colonnes à imputer par ${label}\ncols_impute_${strategy} = []\nif cols_impute_${strategy}:\n`;
      if (applyFrame){
        block += `    ${strategy}_vals = ${fitFrame}[cols_impute_${strategy}].${strategy}()\n`;
        block += `    ${fitFrame}[cols_impute_${strategy}] = ${fitFrame}[cols_impute_${strategy}].fillna(${strategy}_vals)\n`;
        block += `    ${applyFrame}[cols_impute_${strategy}] = ${applyFrame}[cols_impute_${strategy}].fillna(${strategy}_vals)`;
      } else {
        block += `    ${fitFrame}[cols_impute_${strategy}] = ${fitFrame}[cols_impute_${strategy}].fillna(${fitFrame}[cols_impute_${strategy}].${strategy}())`;
      }
      out.push(block);
    });
    return out.join('\n\n');
  }

  // Bloc "encodage catégoriel + scaling" partagé par toutes les tâches tabulaires (ML/DL ET Time
  // Series exogène, cf. genTsCatScalingSection()) — même traitement PAR TYPE DE COLONNE partout. `sourceExpr` :
  // expression Python sur laquelle scaler/preprocessor sont FIT (`X_train` en ML/DL, `train[exog_cols]`
  // en Time Series). `assignExpr` : variable où stocker le résultat correspondant (overwrite direct).
  // `applySourceExpr`/`applyAssignExpr` (optionnels) : second frame (`X_test`/`X_val`/`test[exog_cols]`)
  // — reçoit un `.transform()` avec le MÊME scaler/preprocessor déjà fit sur `sourceExpr`, jamais
  // refit dessus (sinon la distribution de test fuiterait dans le prétraitement du train, cf.
  // Workflow ML ▸ Séparer train/test).
  function genCatScalingPrep(sourceExpr, assignExpr, applySourceExpr, applyAssignExpr){
    const scalers = {standard:'StandardScaler', minmax:'MinMaxScaler', robust:'RobustScaler'};
    const scalerCls = scalers[state.scaling];
    const out = [];

    if (!state.hasCategorical){
      // Que du numérique — pas besoin de ColumnTransformer, scaler appliqué directement
      // (valeurs manquantes déjà traitées ci-dessus, par colonne).
      if (scalerCls){
        let block = `# Mettre les features numériques à l'échelle\n# TODO : ça scale TOUTES les colonnes de ${sourceExpr} — si certaines ne doivent pas\n# l'être (ex: indicateur binaire déjà 0/1), les exclure avant et les recoller après\nfrom sklearn.preprocessing import ${scalerCls}\nscaler = ${scalerCls}()\n${assignExpr} = pd.DataFrame(scaler.fit_transform(${sourceExpr}), columns=${sourceExpr}.columns)`;
        if (applySourceExpr){
          block += `\n${applyAssignExpr} = pd.DataFrame(scaler.transform(${applySourceExpr}), columns=${applySourceExpr}.columns)`;
        }
        out.push(block);
      }
      return out.join('\n\n');
    }

    // Colonnes numériques ET catégorielles présentes : ColumnTransformer applique à CHAQUE type le
    // traitement adapté automatiquement (sélection par dtype pour le numérique ET pour les
    // nominales), plutôt qu'un choix unique pour tout. Seules les ordinales sont déclarées à la
    // main (impossible à distinguer des nominales par dtype seul) — les nominales s'en déduisent
    // automatiquement (dtype object, moins les ordinales), pas de liste à remplir deux fois.
    // Les valeurs manquantes numériques, s'il y en a, sont déjà traitées ci-dessus (par colonne) —
    // le pipeline numérique n'a donc plus besoin d'imputer, juste du scaler.
    const skPreprocessing = [];
    if (scalerCls) skPreprocessing.push(scalerCls);
    skPreprocessing.push('OneHotEncoder', 'OrdinalEncoder');

    let block = `from sklearn.compose import ColumnTransformer, make_column_selector\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.impute import SimpleImputer\n`;
    if (skPreprocessing.length) block += `from sklearn.preprocessing import ${skPreprocessing.join(', ')}\n`;
    block += `\n`;

    let numTransformer;
    if (scalerCls){
      // Pipeline appliqué aux colonnes numériques (sélectionnées automatiquement par dtype)
      block += `# TODO : make_column_selector prend TOUTES les colonnes numériques — si certaines\n# ne doivent pas être scalées (ex: indicateur binaire déjà 0/1), remplace le selector\n# par une liste explicite de colonnes, ou scinde-les dans une branche à part\n`;
      block += `numeric_pipe = Pipeline([\n    ("scaler", ${scalerCls}()),\n])\n\n`;
      numTransformer = `("num", numeric_pipe, make_column_selector(dtype_include="number"))`;
    } else {
      numTransformer = `("num", "passthrough", make_column_selector(dtype_include="number"))`;
    }
    const transformers = [numTransformer];

    // Colonnes ordinales : un dictionnaire {nom de colonne: ordre des catégories} plutôt qu'une
    // liste de listes anonyme — plus lisible à compléter, et cat_cols_ordinal/OrdinalEncoder(categories=...)
    // s'en déduisent directement (list(dict.keys())/list(dict.values()), dans le même ordre).
    const ordinalOrderSnippet = `# TODO : une entrée par colonne catégorielle ordinale — nom de colonne + ordre des\n# catégories (du plus petit au plus grand)\nordinal_order = {\n    "colonne_1": ["low", "medium", "high"],\n}\ncat_cols_ordinal = list(ordinal_order.keys())\n\n`;

    // Colonnes catégorielles AVEC un ordre naturel, et leur ordre (du plus petit au plus grand)
    block += ordinalOrderSnippet;
    // Colonnes catégorielles SANS ordre naturel (ex: couleur, pays) — dérivées automatiquement de
    // TOUTES les colonnes object, moins celles déjà classées comme ordinales ci-dessus (pas de TODO :
    // pas besoin de lister les colonnes catégorielles une seconde fois, cat_cols_ordinal suffit).
    block += `cat_cols_nominal = [\n    c for c in make_column_selector(dtype_include="object")(${sourceExpr}) if c not in cat_cols_ordinal\n]\n\n`;
    // L'imputer (most_frequent) est un no-op si la colonne n'a pas de valeur manquante — pas besoin
    // de savoir à l'avance s'il y en a, il est donc toujours présent (mêmes raisons que ci-dessus).
    const nomSteps = [`("imputer", SimpleImputer(strategy="most_frequent"))`, `("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))`];
    // Pipeline pour les colonnes nominales (pas de scaler : standardiser un 0/1 n'a pas de sens)
    block += `nominal_pipe = Pipeline([\n    ${nomSteps.join(',\n    ')},\n])\n`;
    const ordSteps = [`("imputer", SimpleImputer(strategy="most_frequent"))`];
    ordSteps.push(`("encoder", OrdinalEncoder(categories=list(ordinal_order.values())))`);
    if (scalerCls) ordSteps.push(`("scaler", ${scalerCls}())`);
    // Pipeline pour les colonnes ordinales — scaler APRÈS l'encodage : l'OrdinalEncoder produit des
    // entiers représentant un ordre réel, sur une échelle arbitraire à harmoniser avec le numérique
    block += `ordinal_pipe = Pipeline([\n    ${ordSteps.join(',\n    ')},\n])\n\n`;
    transformers.push(`("cat_nominal", nominal_pipe, cat_cols_nominal)`);
    transformers.push(`("cat_ordinal", ordinal_pipe, cat_cols_ordinal)`);

    // Appliquer à chaque groupe de colonnes son propre traitement, en une seule transformation
    // remainder="passthrough" : sans lui, toute colonne non sélectionnée par aucun des transformers
    // ci-dessus (ni numérique, ni catégorielle) est SUPPRIMÉE par défaut (cf. Workflow ML ▸
    // Preprocessing avec pipeline, avertissement équivalent).
    block += `preprocessor = ColumnTransformer([\n    ${transformers.join(',\n    ')},\n], remainder="passthrough")\n\n${assignExpr} = preprocessor.fit_transform(${sourceExpr})`;
    if (applySourceExpr){
      block += `\n${applyAssignExpr} = preprocessor.transform(${applySourceExpr})`;
    }
    out.push(block);
    return out.join('\n\n');
  }

  // Trois sections DISTINCTES dans le script généré (cf. renderCode()) — fréquence de la série
  // (Time Series uniquement) en premier, puis valeurs manquantes, puis encodage catégoriel/scaling,
  // plutôt qu'un seul bloc "Préparation des données" mélangeant tout. Mêmes fonctions partagées
  // (genMissingValuesPrep/genCatScalingPrep) que le Time Series (genTsMissingSection/
  // genTsCatScalingSection ci-dessous, cf. §8 de doc-implementation/generator-code.md).
  function genFreqSection(){
    if (state.task !== 'timeseries') return ''; // fréquence de série : concept propre au Time Series
    return genTsFreqSection();
  }

  // Second frame produit par genSplit() une fois le split fait — DL nomme train/validation,
  // ML/DL non-DL nomme train/test — réutilisé pour appliquer les stats/le preprocessor fit sur le
  // SEUL frame d'entraînement au second frame (jamais refit dessus, cf. genMissingValuesPrep/
  // genCatScalingPrep ci-dessus).
  function secondSplitFrame(){
    return state.kind === 'dl' ? {X:'X_val', y:'y_val'} : {X:'X_test', y:'y_test'};
  }

  function genMissingSection(){
    if (state.task === 'timeseries') return genTsMissingSection();
    if (state.kind === 'dl' && state.dlArch !== 'tabular') return ''; // géré dans genLoad/genModel
    // Ne pas présumer qu'il y a (ou pas) des valeurs manquantes — le vérifier via une vraie commande
    // plutôt que de deviner. Chaque colonne peut ensuite avoir une raison différente d'en avoir
    // (erreur de collecte, donnée non applicable, catégorie "absente" en soi...) : le traitement se
    // choisit donc PAR COLONNE (supprimer les lignes / imputer par la moyenne / par la médiane),
    // jamais une seule stratégie globale appliquée d'un bloc à tout X. Listes vides = no-op à
    // l'exécution, donc toujours généré, pas besoin de le déclarer à l'avance dans le formulaire.
    // Exécuté APRÈS le split (cf. renderCode()) : stats calculées sur X_train uniquement, jamais
    // recalculées sur X_test/X_val — sinon la distribution de test fuiterait dans l'imputation.
    if (isUnsupervised()) return genMissingValuesPrep('X', null, null, null);
    const second = secondSplitFrame();
    return genMissingValuesPrep('X_train', second.X, 'y_train', second.y);
  }

  function genCatScalingSection(){
    if (state.task === 'timeseries') return genTsCatScalingSection();
    if (state.kind === 'dl' && state.dlArch !== 'tabular') return '';
    if (isUnsupervised()) return genCatScalingPrep('X', 'X');
    const second = secondSplitFrame();
    return genCatScalingPrep('X_train', 'X_train', second.X, second.X);
  }

  // ============================================================
  //  Time Series — pipeline à part entière (rien à voir avec le flux tabulaire/classification/régression
  //  ci-dessus : split contigu, ARIMA/SARIMA/Prophet/darts, pas de train_test_split ni de ColumnTransformer)
  // ============================================================
  function tsIsAuto(){
    return (state.tsModel === 'arima' || state.tsModel === 'sarima') && state.tsAutoOrder;
  }

  function genTsFreqSection(){
    // Combler les dates manquantes dans l'index (fréquence régulière requise) — AVANT tout le
    // reste, split inclus : sinon les nouvelles dates comblées ici arriveraient après coup,
    // désalignées avec le split/les valeurs manquantes/colonnes exogènes traités dans les sections
    // suivantes.
    return `full_range = pd.date_range(df.index.min(), df.index.max(), freq="${state.tsFreq}")\ndf = df.reindex(full_range)`;
  }

  function genTsMissingSection(){
    // Même préparation des valeurs manquantes que ML/DL, exécutée APRÈS le split (cf. genTsSplit()
    // dans renderCode()) : stats calculées sur train, appliquées telles quelles à test — jamais
    // recalculées dessus (même principe que ML/DL, cf. genMissingValuesPrep ci-dessus).
    let out = genMissingValuesPrep('train', 'test', null, null);
    // "value" elle-même est mieux interpolée que moyennée/médianée (ordre temporel), donc traitée à
    // part plutôt que via cols_impute_mean/median (qui s'appliquent aux colonnes exogènes) — chaque
    // partie interpolée séparément (jamais avant le split : un point de test ne doit pas influencer
    // l'interpolation du train, ni l'inverse).
    out += `\n\n# Interpoler "value" (mieux adapté qu'une moyenne/médiane pour une série ordonnée dans le\n# temps) — séparément sur train et test, jamais avant le split\ntrain["value"] = train["value"].interpolate("linear")\ntest["value"] = test["value"].interpolate("linear")`;
    if (state.tsDiagnostic){
      out += `\n\n# ---- Diagnostic (décomposition + stationnarité, sur le train uniquement) ----\nfrom statsmodels.tsa.seasonal import seasonal_decompose\nfrom statsmodels.tsa.stattools import adfuller\nfrom statsmodels.graphics.tsaplots import plot_acf, plot_pacf\nimport matplotlib.pyplot as plt\n\nseasonal_decompose(train["value"], model="additive").plot()\nplt.show()\n\np_value = adfuller(train["value"])[1]\nstationnaire = "stationnaire" if p_value < 0.05 else "NON stationnaire (differencier)"\nprint("ADF p-value :", p_value, "—", stationnaire)\n\nplot_acf(train["value"], lags=50)\nplot_pacf(train["value"], lags=50, c="r")\nplt.show()`;
    }
    return out;
  }

  function genTsCatScalingSection(){
    // Colonnes exogènes éventuelles (en plus de "value") — même traitement par type de colonne que
    // le reste du mémo ; vide (les TODO ci-dessous restent inutiles) pour une série univariée. train/
    // test déjà nettoyés à ce stade (cf. genTsMissingSection(), qui s'exécute avant) — le
    // preprocessor est fit sur train[exog_cols] uniquement, puis seulement transform sur
    // test[exog_cols] (même principe que ML/DL, cf. genCatScalingPrep ci-dessus).
    let out = `# TODO : colonnes exogènes en plus de "value", si le modèle en utilise\n# (ex. SARIMAX(exog=...), Prophet.add_regressor)\nexog_cols = train.columns.drop("value")\n`;
    const catScaling = genCatScalingPrep('train[exog_cols]', 'exog_train', 'test[exog_cols]', 'exog_test');
    if (catScaling) out += `\n${catScaling}`;
    return out;
  }

  function genTsSplit(){
    if (state.tsModel === 'darts') return ''; // darts découpe sa propre TimeSeries dans genTsModel()
    const trainSize = (1 - state.testSize).toFixed(2);
    return `# Split CONTIGU (jamais de shuffle) — sinon fuite de données temporelle\ntrain_size = ${trainSize}\nindex = round(train_size * len(df))\ntrain, test = df.iloc[:index], df.iloc[index:]`;
  }

  function genTsBaseline(){
    if (state.tsModel === 'darts') return '';
    return `# Baseline — prédire la dernière valeur connue (persistence)\ny_pred_baseline = test["value"].shift(1)\ny_pred_baseline.iloc[0] = train["value"].iloc[-1]`;
  }

  function genTsModel(){
    if (state.tsModel === 'prophet'){
      // Prophet attend des colonnes nommées "ds" (date) et "y" (valeur)
      return `from prophet import Prophet\n\ntrain_prophet = train.reset_index().rename(columns={"date": "ds", "value": "y"})\nmodel = Prophet()`;
    }
    if (state.tsModel === 'darts'){
      // darts a son propre objet TimeSeries et son propre split (contigu lui aussi)
      return `from darts import TimeSeries\nfrom darts.models import AutoARIMA\n\nseries = TimeSeries.from_dataframe(df.reset_index(), "date", "value")\ntrain_ts, test_ts = series.split_before(${(1 - state.testSize).toFixed(2)})\n\nmodel = AutoARIMA()`;
    }
    if (tsIsAuto()) return ''; // le modèle EST la recherche auto_arima — cf. genTsTuning()
    if (state.tsModel === 'sarima'){
      return `from statsmodels.tsa.statespace.sarimax import SARIMAX\n\n# TODO : ordre (p,d,q) et ordre saisonnier (P,D,Q,S) à ajuster selon les graphes ACF/PACF ci-dessus\nmodel = SARIMAX(train["value"], order=(1, 1, 1), seasonal_order=(1, 0, 1, ${state.tsSeasonalPeriod}))`;
    }
    return `from statsmodels.tsa.arima.model import ARIMA\n\n# TODO : ordre (p,d,q) à ajuster selon les graphes ACF/PACF ci-dessus\nmodel = ARIMA(train["value"], order=(2, 1, 1))`;
  }

  function genTsTuning(){
    if (!tsIsAuto()) return '';
    const seasonalArgs = state.tsModel === 'sarima'
      ? `seasonal=True, m=${state.tsSeasonalPeriod}, start_p=0, max_p=2, start_P=0, max_P=2`
      : `seasonal=False, start_p=1, max_p=3, start_q=1, max_q=3`;
    // Cherche automatiquement (p,d,q)[,(P,D,Q,S)] par grid search sur l'AIC
    return `import pmdarima as pm\nmodel = pm.auto_arima(\n    train["value"], ${seasonalArgs},\n    trace=True,\n)`;
  }

  function genTsTrain(){
    if (state.tsModel === 'prophet') return `model.fit(train_prophet)`;
    if (state.tsModel === 'darts') return `model.fit(train_ts)`;
    if (tsIsAuto()) return ''; // auto_arima renvoie déjà un modèle FITTÉ
    return `model = model.fit()`;
  }

  function genTsEval(){
    const ms = checkedMetrics();
    if (state.tsModel === 'darts'){
      // Prédire sur toute la durée du jeu de test
      let out = `preds = model.predict(len(test_ts))`;
      if (ms.length){
        out += `\n\nfrom darts.metrics import ${ms.map(m=>m.v).join(', ')}`;
        ms.forEach(m => { out += `\nprint("${m.label} :", ${m.v}(test_ts, preds))`; });
      }
      return out;
    }
    // Prédire sur la période du jeu de test
    let out;
    if (state.tsModel === 'prophet'){
      out = `future = model.make_future_dataframe(periods=len(test), freq="${state.tsFreq}")\nforecast = model.predict(future)\ny_pred = forecast["yhat"].iloc[-len(test):].values`;
    } else if (tsIsAuto()){
      out = `y_pred, conf_int = model.predict(n_periods=len(test), return_conf_int=True)`;
    } else {
      out = `forecast = model.get_forecast(steps=len(test))\ny_pred = forecast.predicted_mean`;
    }
    if (ms.length){
      const skNames = {mae:'mean_absolute_error', rmse:'mean_squared_error', mape:'mean_absolute_percentage_error'};
      const imports = [...new Set(ms.map(m => skNames[m.v]))];
      out += `\n\nfrom sklearn.metrics import ${imports.join(', ')}`;
      ms.forEach(m => {
        if (m.v === 'rmse') out += `\nimport math\nprint("RMSE :", math.sqrt(mean_squared_error(test["value"], y_pred)))`;
        else out += `\nprint("${m.label} :", ${skNames[m.v]}(test["value"], y_pred))`;
      });
    }
    return out;
  }

  function genTsViz(){
    // Comparer train, test réel et prédiction sur le même graphe
    if (state.tsModel === 'darts'){
      return `import matplotlib.pyplot as plt\n\ntrain_ts.plot(label="train")\ntest_ts.plot(label="test (réel)")\npreds.plot(label="prédiction")\nplt.legend()\nplt.title("Prévision")\nplt.show()`;
    }
    return `import matplotlib.pyplot as plt\n\nplt.plot(train.index, train["value"], label="train")\nplt.plot(test.index, test["value"], label="test (réel)")\nplt.plot(test.index, y_pred, label="prédiction")\nplt.legend()\nplt.title("Prévision")\nplt.show()`;
  }

  function genSplit(){
    if (state.task === 'timeseries') return genTsSplit();
    if (isUnsupervised()) return '';
    if (state.kind === 'dl' && state.dlArch === 'image') return '';
    const a = state.kind === 'dl' ? 'X_train, X_val, y_train, y_val' : 'X_train, X_test, y_train, y_test';
    const stratifyArg = (state.task === 'classification' && state.stratify) ? ', stratify=y' : '';
    // Split aléatoire (shuffle par défaut) — OK ici car les observations sont indépendantes
    return `from sklearn.model_selection import train_test_split\n${a} = train_test_split(\n    X, y, test_size=${state.testSize}, random_state=42${stratifyArg}\n)`;
  }

  function genBaseline(){
    if (state.task === 'timeseries') return genTsBaseline();
    if (state.kind !== 'ml' || isUnsupervised()) return '';
    const cls = state.task === 'regression' ? 'DummyRegressor' : 'DummyClassifier';
    const strat = state.task === 'regression' ? 'strategy="mean"' : 'strategy="most_frequent"';
    // Baseline naïve — le modèle final doit faire mieux que ça pour être utile
    return `from sklearn.dummy import ${cls}\nbaseline = ${cls}(${strat})\nbaseline.fit(X_train, y_train)\nprint("Score baseline :", baseline.score(X_test, y_test))`;
  }

  function dlLossOptions(){
    if (state.task === 'regression') return [
      {v:'mse', label:'MSE — Mean Squared Error'},
      {v:'mae', label:'MAE — Mean Absolute Error'},
      {v:'huber', label:'Huber — robuste aux outliers'},
    ];
    if (state.numClasses > 2) return [
      {v:'sparse_categorical_crossentropy', label:'Sparse Categorical Crossentropy (labels entiers)'},
      {v:'categorical_crossentropy', label:'Categorical Crossentropy (labels one-hot)'},
    ];
    return [
      {v:'binary_crossentropy', label:'Binary Crossentropy'},
      {v:'BinaryFocalCrossentropy', label:'Focal Loss — classes déséquilibrées'},
    ];
  }
  function resetDlLoss(){
    const opts = dlLossOptions();
    if (!opts.find(o => o.v === state.dlLoss)) state.dlLoss = opts[0].v;
  }

  function dlOutputSpec(){
    resetDlLoss();
    const loss = state.dlLoss;
    if (state.task === 'regression') return {units:1, activation:'linear', loss};
    if (state.numClasses > 2) return {units:state.numClasses, activation:'softmax', loss};
    return {units:1, activation:'sigmoid', loss};
  }

  function genModel(){
    if (state.task === 'timeseries') return genTsModel();
    if (state.kind === 'ml'){
      const def = currentModelDef();
      // Instancier le modèle
      let code = def.code;
      if (def.criterionOptions){
        resetMlCriterion();
        const opt = def.criterionOptions.find(o => o.v === state.mlCriterion);
        code = code.replace('{{criterion}}', `criterion="${state.mlCriterion}", `).replace('{{criterionNote}}', opt.note);
      }
      return `${def.imp}\n${code}`;
    }
    // Deep Learning — construire l'architecture (couches empilées)
    const out = dlOutputSpec();
    let layersCode;
    if (state.dlArch === 'image'){
      layersCode = `# TODO : adapter la shape d'entrée (hauteur, largeur, canaux) à tes images\n    layers.Input(shape=(64, 64, 3)),\n    layers.Rescaling(1./255),\n    layers.Conv2D(32, (3, 3), activation="relu"),\n    layers.MaxPooling2D((2, 2)),\n    layers.Conv2D(64, (3, 3), activation="relu"),\n    layers.MaxPooling2D((2, 2)),\n    layers.Flatten(),\n    layers.Dense(64, activation="relu"),\n    layers.Dense(${out.units}, activation="${out.activation}"),`;
    } else if (state.dlArch === 'sequence'){
      layersCode = `# TODO : adapter la shape d'entrée (longueur de séquence, nb de features)\n    layers.Input(shape=(n_observations, n_features)),\n    layers.LSTM(64, activation="tanh"),\n    layers.Dense(${out.units}, activation="${out.activation}"),`;
    } else {
      layersCode = `layers.Input(shape=(X_train.shape[1],)),\n    layers.Dense(64, activation="relu"),\n    layers.Dense(64, activation="relu"),\n    layers.Dense(${out.units}, activation="${out.activation}"),`;
    }
    return `from keras import Sequential, layers\n\nmodel = Sequential([\n    ${layersCode}\n])`;
  }

  function genCompile(){
    if (state.kind !== 'dl') return '';
    const out = dlOutputSpec();
    const metricList = checkedMetrics().filter(m => m.dl).map(m => `"${m.dl}"`);
    const skipped = checkedMetrics().filter(m => !m.dl);
    if (!metricList.length) metricList.push(state.task === 'regression' ? '"mae"' : '"accuracy"');
    const note = skipped.length ? `\n# ${skipped.map(m=>m.label).join(', ')} : pas de métrique Keras native\n# calculer après coup sur y_val/model.predict(), cf. étape Évaluer` : '';
    const oneHotNote = out.loss === 'categorical_crossentropy'
      ? `\n# "categorical_crossentropy" attend des labels one-hot :\n# from keras.utils import to_categorical\n# y_train, y_val = to_categorical(y_train), to_categorical(y_val)`
      : '';
    // Configurer la loss, l'optimiseur et les métriques suivies pendant l'entraînement
    return `model.compile(\n    loss="${out.loss}",\n    optimizer="adam",\n    metrics=[${metricList.join(', ')}],\n)${oneHotNote}${note}`;
  }

  function genTuning(){
    if (state.task === 'timeseries') return genTsTuning();
    if (state.kind !== 'ml' || state.tuning === 'none') return '';
    const def = currentModelDef();
    if (!def.grid) return '';
    const cls = state.tuning === 'gridsearch' ? 'GridSearchCV' : 'RandomizedSearchCV';
    const extra = state.tuning === 'randomsearch' ? ', n_iter=30' : '';
    const primary = checkedMetrics()[0];
    const scoring = state.task === 'clustering' ? null : (primary ? primary.v : (state.task==='regression'?'r2':'accuracy'));
    // Chercher les meilleurs hyperparamètres par validation croisée (cv=5), puis garder le meilleur modèle
    return `from sklearn.model_selection import ${cls}\nparam_grid = ${def.grid}\nsearch = ${cls}(model, param_grid, cv=5${scoring?`, scoring="${scoring}"`:''}${extra}, n_jobs=-1)\nsearch.fit(X_train, y_train)\nmodel = search.best_estimator_\nprint("Meilleurs hyperparamètres :", search.best_params_)`;
  }

  function genTrain(){
    if (state.task === 'timeseries') return genTsTrain();
    if (state.kind === 'ml'){
      // Entraîner le modèle (non supervisé : pas de target)
      if (state.task === 'clustering') return `model.fit(X)`;
      // fit_transform combine entraînement et projection — X_reduced sert ensuite en Évaluer/Visualisation
      if (state.task === 'dimreduction') return `X_reduced = model.fit_transform(X)`;
      if (state.tuning !== 'none' && currentModelDef().grid) return ''; // déjà fitté par la recherche d'hyperparamètres
      return `model.fit(X_train, y_train)`;
    }
    // DL
    let cbLines = [];
    if (state.earlyStop) cbLines.push('es');
    const cbSetup = state.earlyStop
      // Arrêter l'entraînement dès que la loss de validation ne s'améliore plus (évite le sur-apprentissage)
      ? `from keras.callbacks import EarlyStopping\nes = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)\n\n`
      : '';
    const dataArgs = state.dlArch === 'image'
      ? `train_ds,\n    validation_data=val_ds,`
      : `X_train, y_train,\n    validation_data=(X_val, y_val),`;
    // Entraîner sur les epochs, en suivant la loss de validation
    return `${cbSetup}history = model.fit(\n    ${dataArgs}\n    epochs=100,\n    batch_size=32,${cbLines.length ? `\n    callbacks=[${cbLines.join(', ')}],` : ''}\n)`;
  }

  function genEval(){
    if (state.task === 'timeseries') return genTsEval();
    if (state.kind === 'ml'){
      if (state.task === 'clustering'){
        // Inertia : somme des distances au carré aux centroïdes (plus bas = clusters plus compacts)
        let out = `print("Inertia :", model.inertia_)`;
        if (state.metrics.silhouette){
          out += `\n\nfrom sklearn.metrics import silhouette_score\nprint("Silhouette Score :", silhouette_score(X, model.labels_))`;
        }
        return out;
      }
      if (state.task === 'dimreduction'){
        // Variance expliquée : combien d'information chaque composante capture (sert à choisir k)
        return `print("Variance expliquée par composante :", model.explained_variance_ratio_)\nprint("Variance expliquée cumulée :", model.explained_variance_ratio_.cumsum())`;
      }
      const ms = checkedMetrics();
      // Prédire sur le jeu de test, puis calculer les métriques choisies
      if (!ms.length) return `y_pred = model.predict(X_test)`;
      const rmse = ms.find(m => m.v === 'rmse');
      const skMetrics = ms.filter(m => m.sk);
      const imp = skMetrics.length ? `from sklearn.metrics import ${skMetrics.map(m=>m.sk).join(', ')}\n` : '';
      let out = `${imp}y_pred = model.predict(X_test)\n`;
      skMetrics.forEach(m => {
        const call = (m.v === 'precision' || m.v === 'recall' || m.v === 'f1')
          ? `${m.sk}(y_test, y_pred, average="binary" if len(set(y_test)) == 2 else "macro")`
          : (m.v === 'roc_auc' ? `${m.sk}(y_test, model.predict_proba(X_test)[:, 1])` : `${m.sk}(y_test, y_pred)`);
        out += `print("${m.label} :", ${call})\n`;
      });
      if (rmse){
        out += `import math\nfrom sklearn.metrics import mean_squared_error\nprint("RMSE :", math.sqrt(mean_squared_error(y_test, y_pred)))\n`;
      }
      let cv = '';
      if (state.crossval){
        const primary = ms[0];
        // Vérifier que le score n'est pas dû au hasard du split (moyenne sur 5 folds)
        cv = `\nfrom sklearn.model_selection import cross_validate\ncv_results = cross_validate(model, X_train, y_train, cv=5, scoring="${primary.v}")\nprint("Score CV moyen (${primary.label}) :", cv_results["test_score"].mean())`;
      }
      return out.trim() + cv;
    }
    // DL — évaluer sur le jeu de validation
    const dataArgs = state.dlArch === 'image' ? 'val_ds' : 'X_val, y_val';
    return `model.evaluate(${dataArgs})`;
  }

  function genViz(){
    if (state.task === 'timeseries') return genTsViz();
    if (state.kind === 'dl'){
      // Courbes d'apprentissage : train vs validation (un écart qui grandit = sur-apprentissage)
      let out = `import matplotlib.pyplot as plt\n\nplt.plot(history.history["loss"], label="train")\nplt.plot(history.history["val_loss"], label="val")\nplt.xlabel("Epoch")\nplt.ylabel("Loss")\nplt.legend()\nplt.title("Courbes d'apprentissage")\nplt.show()`;
      if (state.task === 'classification'){
        const predToLabels = state.numClasses > 2
          ? 'np.argmax(model.predict(X_val), axis=1)'
          : '(model.predict(X_val) > 0.5).astype(int)';
        if (state.dlArch === 'image'){
          // val_ds ne donne pas directement un array y_val/X_val exploitable par sklearn — il faut
          // dérouler le générateur pour récupérer les vraies étiquettes avant de tracer la matrice.
          out += `\n\nimport numpy as np\nfrom sklearn.metrics import ConfusionMatrixDisplay\ny_val = np.concatenate([y for _, y in val_ds], axis=0)\ny_pred = ${state.numClasses > 2 ? 'np.argmax(model.predict(val_ds), axis=1)' : '(model.predict(val_ds) > 0.5).astype(int)'}\nConfusionMatrixDisplay.from_predictions(y_val, y_pred)\nplt.show()`;
        } else {
          // Matrice de confusion sur le jeu de validation
          out += `\n\nfrom sklearn.metrics import ConfusionMatrixDisplay\ny_pred = ${predToLabels}\nConfusionMatrixDisplay.from_predictions(y_val, y_pred)\nplt.show()`;
        }
      }
      return out;
    }
    if (state.task === 'regression'){
      // Résidus attendus centrés autour de 0, sans motif visible (sinon le modèle rate un signal)
      return `import matplotlib.pyplot as plt\n\nresiduals = y_test - y_pred\nplt.scatter(y_pred, residuals)\nplt.axhline(0, color="red", linestyle="--")\nplt.xlabel("Prédictions")\nplt.ylabel("Résidus")\nplt.title("Analyse des résidus")\nplt.show()`;
    }
    if (state.task === 'classification'){
      // Matrice de confusion sur le jeu de test
      return `import matplotlib.pyplot as plt\nfrom sklearn.metrics import ConfusionMatrixDisplay\n\nConfusionMatrixDisplay.from_estimator(model, X_test, y_test)\nplt.show()`;
    }
    if (state.task === 'dimreduction'){
      // Courbe de la méthode du coude (variance cumulée) + projection sur les 2 premières composantes
      return `import matplotlib.pyplot as plt\nimport numpy as np\n\nplt.plot(np.cumsum(model.explained_variance_ratio_))\nplt.xlabel("Nombre de composantes")\nplt.ylabel("Variance expliquée cumulée")\nplt.title("Méthode du coude")\nplt.show()\n\nplt.scatter(X_reduced[:, 0], X_reduced[:, 1])\nplt.xlabel("Composante 1")\nplt.ylabel("Composante 2")\nplt.title("Projection 2D")\nplt.show()`;
    }
    return `import matplotlib.pyplot as plt\n\n# TODO : choisir les 2 features à afficher (ici les 2 premières colonnes de X)\nplt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=model.labels_, cmap="viridis")\nplt.title("Clusters")\nplt.show()`;
  }

  // Fin du script PRINCIPAL : sauvegarde du modèle entraîné — TOUJOURS générée (pas une option :
  // sans ça, le script d'usage séparé ci-dessous n'aurait rien à charger). Reste dans le même
  // script puisque `model` y existe déjà. cf. genUsage() pour le bloc séparé (charge + prédit).
  function genSaveModel(){
    return state.kind === 'ml'
      ? `import pickle\npickle.dump(model, open("model.pkl", "wb"))`
      : `model.save("model.keras")`;
  }

  // Bloc "Utilisation finale" — VOLONTAIREMENT dans un script séparé (cf. #code-output-usage) : en
  // pratique on l'exécute plus tard / ailleurs (autre notebook, mise en prod), donc `model` n'existe
  // plus en mémoire — il faut le recharger depuis le disque (le modèle a toujours été sauvegardé
  // dans le script principal ci-dessus, cf. genSaveModel()).
  function genUsage(){
    if (state.kind === 'ml'){
      // PCA/TruncatedSVD projettent (.transform()), ils ne "prédisent" rien — les autres modèles ML prédisent
      const action = state.task === 'dimreduction'
        ? `# Projeter une nouvelle donnée dans l'espace réduit\n# TODO : remplir new_data avec les mêmes colonnes que X à l'entraînement\n# new_data = pd.DataFrame([...], columns=X.columns)\n# model.transform(new_data)`
        : `# Prédire sur une nouvelle donnée\n# TODO : remplir new_data avec les mêmes colonnes que X à l'entraînement\n# new_data = pd.DataFrame([...], columns=X.columns)\n# model.predict(new_data)`;
      return `import pickle\n\nmodel = pickle.load(open("model.pkl", "rb"))\n\n${action}`;
    }
    return `from keras.models import load_model\n\nmodel = load_model("model.keras")\n\n# Prédire sur une nouvelle donnée\n# TODO : remplir new_data avec la même forme (shape) que les données d'entraînement\n# model.predict(new_data)`;
  }

  function renderCode(){
    const sections = [
      section('Charger les données', genLoad()),
      section('Explorer', genExploreSection()),
      section('Nettoyer', genCleanSection()),
      section('Fréquence de la série', genFreqSection()),
      section('Split ' + (state.task==='clustering' ? '' : (state.kind==='dl' ? 'train / validation' : 'train / test')), genSplit()),
      section('Conversion de types', genTypesSection()),
      section('Valeurs manquantes', genMissingSection()),
      section('Colonnes catégorielles & scaling', genCatScalingSection()),
      section('Baseline', genBaseline()),
      section(state.kind==='ml' ? 'Modèle' : 'Architecture', genModel()),
      section('Compiler', genCompile()),
      section("Recherche d'hyperparamètres (tuning)", genTuning()),
      section('Entraîner', genTrain()),
      section('Évaluer' + (state.kind==='ml' && state.crossval && !isUnsupervised() && state.task!=='timeseries' ? ' & vérifier (cross-validation)' : ''), genEval()),
      section('Visualisation', genViz()),
      section('Sauvegarder le modèle', genSaveModel()),
    ].filter(Boolean);
    const rawBody = sections.map((s, i) => `# ${'─'.repeat(58)}\n# ${i+1} · ${s.title}\n# ${'─'.repeat(58)}\n${s.body}\n`).join('\n');
    const {imports, rest} = extractImports(rawBody);
    const importBlock = imports.length ? imports.join('\n') + '\n\n' : '';
    document.getElementById('code-output-requirements').textContent = genRequirementsBlock(imports);
    document.getElementById('code-output').textContent = genHeader() + '\n' + importBlock + rest;
    renderUsageCode(); // même state pilote les deux scripts — toujours les regénérer ensemble
  }

  // Script séparé (cf. commentaire sur genUsage() ci-dessus) — pas de découpage en étapes numérotées,
  // c'est un petit script autonome à part entière ; imports regroupés en haut, même logique que renderCode().
  function renderUsageCode(){
    const {imports, rest} = extractImports(genUsage());
    const importBlock = imports.length ? imports.join('\n') + '\n\n' : '';
    document.getElementById('code-output-usage-requirements').textContent = genRequirementsBlock(imports);
    document.getElementById('code-output-usage').textContent = importBlock + rest;
  }

  function wireCopyButton(btnId, sourceId){
    const btn = document.getElementById(btnId);
    btn.addEventListener('click', () => {
      const text = document.getElementById(sourceId).textContent;
      navigator.clipboard.writeText(text).then(() => {
        btn.textContent = 'Copié ✓';
        btn.classList.add('copied');
        setTimeout(() => { btn.textContent = 'Copier'; btn.classList.remove('copied'); }, 1500);
      });
    });
  }
  wireCopyButton('code-copy-btn-usage', 'code-output-usage');
  wireCopyButton('code-copy-btn-usage-requirements', 'code-output-usage-requirements');

  wireCopyButton('code-copy-btn', 'code-output');
  wireCopyButton('code-copy-btn-requirements', 'code-output-requirements');

  renderForm();
  renderCode();
})();
