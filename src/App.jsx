import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  BrainCircuit,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleAlert,
  Database,
  FileSpreadsheet,
  FlaskConical,
  HeartPulse,
  LayoutDashboard,
  LoaderCircle,
  LockKeyhole,
  MoreHorizontal,
  PanelLeftClose,
  ShieldCheck,
  Sparkles,
  Target,
  Trash2,
  TrendingUp,
  UploadCloud,
  X,
  Zap,
} from 'lucide-react'
import { DEFAULT_MAX_UPLOAD_BYTES, deleteDataset, formatUploadLimit, getHealth, predict, trainModels, uploadCsv } from './lib/api.js'

const navigation = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'dataset', label: 'Data & preprocessing', icon: Database },
  { id: 'training', label: 'Model training', icon: BrainCircuit },
  { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
  { id: 'prediction', label: 'Prediction studio', icon: Target },
]

const modelOptions = [
  { key: 'knn', name: 'K-Nearest Neighbors', short: 'KNN', icon: Activity, detail: 'Learns by comparing nearby records.' },
  { key: 'decision_tree', name: 'Decision Tree', short: 'Tree', icon: GitTreeIcon, detail: 'Learns a sequence of feature rules.' },
]

function GitTreeIcon({ size = 20, strokeWidth = 2 }) {
  return <BrainCircuit size={size} strokeWidth={strokeWidth} />
}

function formatNumber(value) {
  return new Intl.NumberFormat().format(value ?? 0)
}

function prettyMetric(value) {
  return `${(value * 100).toFixed(1)}%`
}

function riskLabel(value) {
  if (Number(value) === 0) return '0 · Low Risk'
  if (Number(value) === 1) return '1 · High Risk'
  return String(value)
}

function App() {
  const fileInputRef = useRef(null)
  const [activeNav, setActiveNav] = useState('overview')
  const [apiOnline, setApiOnline] = useState(false)
  const [maxUploadBytes, setMaxUploadBytes] = useState(DEFAULT_MAX_UPLOAD_BYTES)
  const [dataset, setDataset] = useState(null)
  const [target, setTarget] = useState('')
  const [selectedModels, setSelectedModels] = useState(['knn', 'decision_tree'])
  const [training, setTraining] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [trainingBusy, setTrainingBusy] = useState(false)
  const [predictionBusy, setPredictionBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [predictionModel, setPredictionModel] = useState('')
  const [predictionResult, setPredictionResult] = useState(null)
  const [formValues, setFormValues] = useState({})
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)

  useEffect(() => {
    getHealth().then((health) => {
      setApiOnline(true)
      if (Number.isFinite(Number(health.max_upload_bytes))) setMaxUploadBytes(Number(health.max_upload_bytes))
    }).catch(() => setApiOnline(false))
  }, [])

  useEffect(() => {
    const onScroll = () => {
      const ids = navigation.map((item) => item.id)
      let current = ids[0]
      for (const id of ids) {
        const element = document.getElementById(id)
        if (element && element.getBoundingClientRect().top <= 150) current = id
      }
      setActiveNav(current)
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  const columns = dataset?.columns ?? []
  const nonTargetColumns = columns.filter((column) => column.name !== target)
  const usableFeatures = training?.numeric_features?.length + training?.categorical_features?.length || nonTargetColumns.length
  const totalMissing = dataset?.missing_cells ?? 0
  const readyModels = training?.results ?? []
  const availablePredictionModels = readyModels.map((result) => result.key)
  const selectedPredictionModel = availablePredictionModels.includes(predictionModel)
    ? predictionModel
    : availablePredictionModels[0] || ''

  const validationRatio = useMemo(() => {
    if (!dataset?.row_count) return 0
    return Math.min((totalMissing / (dataset.row_count * Math.max(dataset.column_count, 1))) * 100, 100)
  }, [dataset, totalMissing])

  const scrollTo = (id) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    setActiveNav(id)
  }

  async function handleUpload(file) {
    if (!file) return
    setError('')
    setNotice('')
    setUploading(true)
    try {
      const nextDataset = await uploadCsv(file, maxUploadBytes)
      if (dataset?.dataset_id) deleteDataset(dataset.dataset_id).catch(() => {})
      setDataset(nextDataset)
      setTarget(nextDataset.columns.some((column) => column.name === 'risk') ? 'risk' : '')
      setTraining(null)
      setPredictionResult(null)
      setFormValues({})
      const duplicateNote = nextDataset.duplicates_removed
        ? ` The notebook preprocessing removed ${formatNumber(nextDataset.duplicates_removed)} duplicate row(s).`
        : ''
      setNotice(`${file.name} is ready. The notebook's risk target is selected.${duplicateNote}`)
      setApiOnline(true)
      scrollTo('dataset')
    } catch (uploadError) {
      setError(uploadError.message)
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  async function clearWorkspace() {
    if (dataset?.dataset_id) {
      try {
        await deleteDataset(dataset.dataset_id)
      } catch {
        // The API may have restarted; local state still needs to be cleared.
      }
    }
    setDataset(null)
    setTarget('')
    setTraining(null)
    setPredictionResult(null)
    setFormValues({})
    setError('')
    setNotice('Workspace cleared. No uploaded rows or trained models remain in the active session.')
  }

  async function handleTrain() {
    if (!dataset || !target || selectedModels.length === 0) return
    setError('')
    setNotice('')
    setTrainingBusy(true)
    setPredictionResult(null)
    try {
      const result = await trainModels({
        dataset_id: dataset.dataset_id,
        target,
        models: selectedModels,
        test_size: 0.20,
      })
      setTraining(result)
      setPredictionModel(result.results[0]?.key || '')
      setFormValues({})
      setNotice('Training complete. Metrics below were calculated on the held-out rows from this CSV.')
      setTimeout(() => scrollTo('evaluation'), 100)
    } catch (trainError) {
      setError(trainError.message)
    } finally {
      setTrainingBusy(false)
    }
  }

  async function handlePredict(event) {
    event.preventDefault()
    if (!dataset || !selectedPredictionModel) return
    setError('')
    setPredictionBusy(true)
    try {
      const result = await predict(dataset.dataset_id, {
        model: selectedPredictionModel,
        records: [formValues],
      })
      setPredictionResult(result)
    } catch (predictError) {
      setError(predictError.message)
    } finally {
      setPredictionBusy(false)
    }
  }

  function toggleModel(key) {
    setSelectedModels((current) => current.includes(key)
      ? current.filter((item) => item !== key)
      : [...current, key])
  }

  const modelLabel = (key) => modelOptions.find((item) => item.key === key)?.name || key

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarCollapsed ? 'sidebar--collapsed' : ''}`}>
        <div className="brand-row">
          <div className="brand-mark"><HeartPulse size={19} strokeWidth={2.3} /></div>
          {!sidebarCollapsed && <div className="brand-copy"><strong>medpredict<span>AI</span></strong><small>CLINICAL DATA STUDIO</small></div>}
          <button className="icon-button sidebar-toggle" aria-label="Collapse sidebar" onClick={() => setSidebarCollapsed(!sidebarCollapsed)}>
            <PanelLeftClose size={17} />
          </button>
        </div>

        {!sidebarCollapsed && <div className="workspace-label">WORKSPACE</div>}
        <nav className="side-nav" aria-label="Main navigation">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button key={id} className={`nav-item ${activeNav === id ? 'nav-item--active' : ''}`} onClick={() => scrollTo(id)} title={sidebarCollapsed ? label : undefined}>
              <Icon size={18} strokeWidth={1.9} />
              {!sidebarCollapsed && <span>{label}</span>}
              {!sidebarCollapsed && id === 'dataset' && dataset && <span className="nav-dot" />}
            </button>
          ))}
        </nav>

        {!sidebarCollapsed && <div className="sidebar-bottom">
          <div className="privacy-card">
            <div className="privacy-icon"><LockKeyhole size={15} /></div>
            <div><strong>Private by design</strong><p>Files stay in this local session.</p></div>
          </div>
          <div className="sidebar-user">
            <div className="user-avatar">MP</div>
            <div className="user-label"><strong>Research workspace</strong><span>Local environment</span></div>
            <MoreHorizontal size={18} className="user-more" />
          </div>
        </div>}
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-slash">/</span><strong>Overview</strong></div>
          <div className="topbar-right">
            <div className={`api-status ${apiOnline ? 'api-status--online' : ''}`}><span className="status-pip" />{apiOnline ? 'API connected' : 'API offline'}</div>
            {dataset && <button className="quiet-button clear-button" onClick={clearWorkspace}><Trash2 size={15} /> Clear workspace</button>}
            <button className="avatar-small" aria-label="Research workspace">MP</button>
          </div>
        </header>

        <div className="page-content">
          <section id="overview" className="hero-section page-section">
            <div className="hero-copy">
              <div className="eyebrow"><span className="eyebrow-icon"><Sparkles size={13} /></span> DATA SCIENCE WORKSPACE <span className="eyebrow-dot">•</span> {new Date().toLocaleDateString(undefined, { month: 'long', day: 'numeric', year: 'numeric' })}</div>
              <h1>Good work starts<br />with <span>good data.</span></h1>
              <p className="hero-subtitle">Explore your dataset, train transparent baseline models, and inspect what the numbers can tell you.</p>
              <div className="hero-actions">
                <button className="primary-button" onClick={() => fileInputRef.current?.click()} disabled={uploading}>
                  {uploading ? <LoaderCircle className="spin" size={17} /> : <UploadCloud size={17} />}
                  {uploading ? 'Uploading CSV…' : dataset ? 'Upload another CSV' : 'Upload a dataset'}
                  {!uploading && <ArrowRight size={16} />}
                </button>
                <button className="text-button" onClick={() => scrollTo(dataset ? 'training' : 'dataset')}>
                  {dataset ? 'Continue analysis' : 'Explore the workflow'} <ArrowUpRight size={15} />
                </button>
              </div>
              <input ref={fileInputRef} type="file" accept=".csv,text/csv" className="sr-only" onChange={(event) => handleUpload(event.target.files?.[0])} />
            </div>

            <div className="hero-art" aria-hidden="true">
              <div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" />
              <div className="art-cross cross-one" /><div className="art-cross cross-two" />
              <div className="art-center"><div className="art-pulse"><Activity size={29} strokeWidth={1.8} /></div><span className="art-glow" /></div>
              <div className="float-card float-card-top"><span className="float-icon teal"><TrendingUp size={15} /></span><div><strong>{training ? prettyMetric(training.results[0]?.metrics.accuracy ?? 0) : '—'}</strong><small>{training ? 'holdout accuracy' : 'your results live here'}</small></div></div>
              <div className="float-card float-card-bottom"><span className="float-icon lavender"><ShieldCheck size={16} /></span><div><strong>{dataset ? 'Data loaded' : 'Your data stays local'}</strong><small>{dataset ? `${formatNumber(dataset.row_count)} rows in this session` : 'No sample records included'}</small></div></div>
              <div className="art-label label-top">MODEL LAB <span>✳</span></div>
              <div className="art-label label-bottom">DATA IN · INSIGHT OUT</div>
            </div>
          </section>

          {error && <div className="message-banner message-banner--error" role="alert"><CircleAlert size={17} /><span>{error}</span><button onClick={() => setError('')} aria-label="Dismiss error"><X size={16} /></button></div>}
          {notice && !error && <div className="message-banner message-banner--success" role="status"><CheckCircle2 size={17} /><span>{notice}</span><button onClick={() => setNotice('')} aria-label="Dismiss message"><X size={16} /></button></div>}

          <section className="stat-grid" aria-label="Dataset summary">
            <StatCard icon={Database} tone="teal" label="Dataset rows" value={dataset ? formatNumber(dataset.row_count) : '—'} detail={dataset ? dataset.filename : 'Waiting for upload'} />
            <StatCard icon={BarChart3} tone="blue" label="Data columns" value={dataset ? formatNumber(dataset.column_count) : '—'} detail={dataset ? `${formatNumber(Math.max(dataset.column_count - (target ? 1 : 0), 0))} potential features` : 'Features and target'} />
            <StatCard icon={Activity} tone="amber" label="Missing values" value={dataset ? formatNumber(totalMissing) : '—'} detail={dataset ? `${validationRatio.toFixed(1)}% of all cells` : 'Computed from your CSV'} />
            <StatCard icon={BrainCircuit} tone="violet" label="Models trained" value={training ? formatNumber(training.results.length) : '0'} detail={training ? `Evaluated on ${formatNumber(training.test_rows)} held-out rows` : 'No model trained yet'} />
          </section>

          <section id="dataset" className="page-section content-grid section-gap">
            <div className="panel dataset-panel">
              <SectionHeading number="01" icon={FileSpreadsheet} title="Data & preprocessing" subtitle="Bring in a CSV and understand the shape of your data." />
              {!dataset ? (
                <button className={`dropzone ${dragging ? 'dropzone--active' : ''}`} onClick={() => fileInputRef.current?.click()}
                  onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => { event.preventDefault(); setDragging(false); handleUpload(event.dataTransfer.files?.[0]) }}>
                  <span className="upload-emblem"><UploadCloud size={22} /></span>
                  <strong>{uploading ? 'Reading your CSV…' : 'Drop your CSV here'}</strong>
                  <span>or <b>browse files</b> from your computer</span>
                  <small>CSV format · up to {formatUploadLimit(maxUploadBytes)} · no example data is bundled</small>
                </button>
              ) : (
                <div className="loaded-dataset">
                  <div className="file-summary">
                    <div className="file-icon"><FileSpreadsheet size={19} /></div>
                    <div className="file-details"><strong>{dataset.filename}</strong><span>{formatNumber(dataset.row_count)} rows <i>·</i> {formatNumber(dataset.column_count)} columns</span></div>
                    <span className="loaded-pill"><Check size={13} /> Loaded</span>
                    <button className="icon-button small-icon" onClick={() => fileInputRef.current?.click()} aria-label="Replace CSV"><MoreHorizontal size={18} /></button>
                  </div>
                  <div className="subsection-title"><span>Column profile</span><small>ACTUAL VALUES FROM UPLOAD</small></div>
                  <div className="column-profile">
                    {columns.map((column) => {
                      const ratio = dataset.row_count ? column.missing / dataset.row_count : 0
                      return <div className="column-line" key={column.name}>
                        <div className="column-line-top"><span className="column-name" title={column.name}>{column.name}</span><span className="column-kind">{column.kind}</span><span className="column-count">{formatNumber(column.unique)} unique</span><span className="column-missing">{formatNumber(column.missing)} missing</span></div>
                        <div className="micro-track"><div className="micro-fill" style={{ width: `${Math.max(ratio * 100, column.missing > 0 ? 2 : 0)}%` }} /></div>
                      </div>
                    })}
                  </div>
                  <div className="target-picker">
                    <div className="target-picker-copy"><span className="target-icon"><Target size={15} /></span><div><strong>Notebook target</strong><small>risk · 0 = Low Risk · 1 = High Risk</small></div></div>
                    <label className="select-wrap">
                      <select value={target} onChange={(event) => { setTarget(event.target.value); setTraining(null); setPredictionResult(null); setNotice(''); }}>
                        <option value="">Notebook target unavailable</option>
                        <option value="risk">risk (Low Risk / High Risk)</option>
                      </select><ChevronDown size={15} />
                    </label>
                  </div>
                  {target && <div className="target-confirm"><CheckCircle2 size={15} /><span><b>{target}</b> is set as the target. The ten notebook features will be used in the specified order.</span></div>}
                  <div className="preview-table-wrap">
                    <div className="subsection-title preview-heading"><span>Data preview</span><small>FIRST {dataset.preview.length} ROWS</small></div>
                    <DataPreview dataset={dataset} />
                  </div>
                </div>
              )}
            </div>

            <aside className="panel readiness-panel">
              <div className="side-panel-heading"><span className="side-panel-icon"><FlaskConical size={17} /></span><span>Preprocessing notes</span><span className="live-chip">LIVE</span></div>
              <p className="side-panel-intro">Your data is checked before any model sees it.</p>
              <div className="readiness-score">
                <div className="ring-wrap"><svg viewBox="0 0 64 64" className="ring"><circle cx="32" cy="32" r="27" className="ring-track" /><circle cx="32" cy="32" r="27" className="ring-progress" style={{ strokeDasharray: `${169.65 * (dataset ? Math.max(0.08, 1 - validationRatio / 100) : 0)} 169.65` }} /></svg><span>{dataset ? `${Math.round(100 - validationRatio)}%` : '—'}</span></div>
                <div><strong>{dataset ? 'Data coverage' : 'No data yet'}</strong><small>{dataset ? 'Based on non-missing cells' : 'Upload a CSV to calculate'}</small></div>
              </div>
              <div className="check-list">
                <CheckRow done={!!dataset} title="CSV structure checked" detail={dataset ? `${dataset.column_count} column headers found` : 'Waiting for upload'} />
                <CheckRow done={!!dataset} title="Missing values counted" detail={dataset ? `${formatNumber(totalMissing)} cells need review` : 'Uses your uploaded rows'} />
                <CheckRow done={!!target} title="Prediction target chosen" detail={target || 'Choose one column to predict'} />
                <CheckRow done={!!training} title="Preprocessing fitted" detail={training ? 'Fitted on training rows only' : 'Happens when you train'} />
              </div>
              <div className="info-callout"><ShieldCheck size={15} /><span>The notebook validates and encodes the uploaded rows without filling missing values. KNN scaling is fitted on training rows only.</span></div>
            </aside>
          </section>

          <section id="training" className="page-section section-gap">
            <div className="section-title-row"><SectionHeading number="02" icon={BrainCircuit} title="Model training" subtitle="Train the notebook's KNN and Decision Tree classifiers." /><div className="step-badge"><span className="step-dot" /> STEP 2 OF 4</div></div>
            <div className="panel training-panel">
              <div className="training-topline"><div><h3>Notebook classifiers</h3><p>Both use risk labels 0 (Low Risk) and 1 (High Risk), with the same stratified split.</p></div><div className="repro-chip"><LockKeyhole size={13} /> Reproducible split <b>·</b> seed 42</div></div>
              <div className="model-choice-grid">
                {modelOptions.map(({ key, name, short, icon: Icon, detail }) => {
                  const checked = selectedModels.includes(key)
                  return <button key={key} className={`model-choice ${checked ? 'model-choice--selected' : ''}`} onClick={() => toggleModel(key)} aria-pressed={checked}>
                    <span className={`model-choice-icon ${key === 'knn' ? 'model-choice-icon--teal' : 'model-choice-icon--blue'}`}><Icon size={20} /></span>
                    <span className="model-choice-copy"><strong>{name}</strong><small>{detail}</small></span>
                    <span className={`choice-check ${checked ? 'choice-check--on' : ''}`}>{checked && <Check size={13} />}</span>
                  </button>
                })}
              </div>
              <div className="training-controls">
                <div className="holdout-control"><div className="control-copy"><strong>Evaluation holdout</strong><small>Notebook setting · stratified</small></div><label className="select-wrap compact-select"><select value="0.2" disabled><option value="0.2">20% of rows</option></select><ChevronDown size={14} /></label></div>
                <div className="train-summary"><span className="summary-dot" />{dataset && target ? `${formatNumber(dataset.row_count)} source rows · ${target} target` : 'Upload a dataset and choose a target to continue'}</div>
                <button className="primary-button train-button" onClick={handleTrain} disabled={!dataset || !target || selectedModels.length === 0 || trainingBusy}>
                  {trainingBusy ? <LoaderCircle className="spin" size={17} /> : <Zap size={16} />}{trainingBusy ? 'Training models…' : 'Train selected models'}<ArrowRight size={16} />
                </button>
              </div>
              <div className="pipeline-note"><Sparkles size={14} /><span><b>Notebook settings:</b> KNN uses StandardScaler and 15 neighbors; Decision Tree uses max_depth 5. Both use random_state 42 and a stratified 80/20 split.</span></div>
            </div>
          </section>

          <section id="evaluation" className="page-section section-gap">
            <div className="section-title-row"><SectionHeading number="03" icon={BarChart3} title="Evaluation" subtitle="A transparent readout of held-out performance." /><div className="step-badge"><span className="step-dot step-dot--muted" /> STEP 3 OF 4</div></div>
            {!training ? <div className="panel empty-evaluation"><div className="empty-chart-icon"><BarChart3 size={24} /></div><div><strong>Your evaluation will appear here</strong><p>Train one or both models to calculate metrics from your dataset’s holdout rows. No preset results are shown.</p></div><button className="subtle-button" onClick={() => scrollTo('training')}>Configure models <ArrowRight size={15} /></button></div> : (
              <div className="evaluation-grid">
                {training.results.map((result) => <EvaluationCard key={result.key} result={result} trainRows={training.train_rows} testRows={training.test_rows} />)}
                <div className="panel evaluation-notes">
                  <div className="side-panel-heading"><span className="side-panel-icon"><ShieldCheck size={17} /></span><span>Evaluation context</span></div>
                  <div className="split-stats"><div><small>TRAINING ROWS</small><strong>{formatNumber(training.train_rows)}</strong></div><div><small>HOLDOUT ROWS</small><strong>{formatNumber(training.test_rows)}</strong></div></div>
                  <div className="target-row"><span>Target</span><strong>{training.target}</strong></div>
                  <div className="target-row"><span>Features used</span><strong>{usableFeatures}</strong></div>
                  {training.dropped_target_rows > 0 && <div className="target-row"><span>Rows missing target</span><strong>{training.dropped_target_rows} excluded</strong></div>}
                  {training.dropped_empty_features?.length > 0 && <div className="target-row target-row--warning"><span>Empty features</span><strong>{training.dropped_empty_features.join(', ')}</strong></div>}
                  {training.split_note && <div className="split-warning"><CircleAlert size={15} /><span>{training.split_note}</span></div>}
                  <div className="metric-key"><span className="legend-dot" /> Scores are macro averages, giving each class equal weight.</div>
                </div>
              </div>
            )}
            {training && <div className="honesty-note"><ShieldCheck size={15} /><span>Results describe this holdout split only. They do not establish clinical validity or performance on future patients.</span></div>}
          </section>

          <section id="prediction" className="page-section section-gap prediction-section">
            <div className="section-title-row"><SectionHeading number="04" icon={Target} title="Prediction studio" subtitle="Try a single feature profile with a trained model." /><div className="step-badge"><span className="step-dot step-dot--muted" /> STEP 4 OF 4</div></div>
            <div className="prediction-layout">
              <div className="panel prediction-form-panel">
                <div className="prediction-form-heading"><div className="prediction-symbol"><Target size={18} /></div><div><h3>Enter feature values</h3><p>The model will return a class label for these inputs.</p></div></div>
                {!dataset || !training ? <div className="prediction-empty"><div className="empty-small-icon"><BrainCircuit size={19} /></div><span>Upload a CSV and train a model before making a prediction.</span><button className="text-button" onClick={() => scrollTo(dataset ? 'training' : 'dataset')}>{dataset ? 'Go to model training' : 'Upload a dataset'} <ArrowRight size={14} /></button></div> : (
                  <form onSubmit={handlePredict}>
                    <div className="prediction-fields">
                      {nonTargetColumns.filter((column) => !training.dropped_empty_features?.includes(column.name)).map((column) => (
                        <label className="field-label" key={column.name}><span>{column.name}<small>{column.name === 'gender_male' ? '0 or 1' : 'required'}</small></span>
                          {column.name === 'gender_male'
                            ? <select required value={formValues[column.name] ?? ''} onChange={(event) => setFormValues({ ...formValues, [column.name]: event.target.value })}><option value="">Choose</option><option value="0">0 · Female</option><option value="1">1 · Male</option></select>
                            : <input required type="number" step="any" value={formValues[column.name] ?? ''} placeholder="Required numeric value" onChange={(event) => setFormValues({ ...formValues, [column.name]: event.target.value })} />}
                        </label>
                      ))}
                    </div>
                    <div className="prediction-form-bottom"><label className="model-select-label"><span>Trained model</span><span className="select-wrap compact-select"><select value={selectedPredictionModel} onChange={(event) => { setPredictionModel(event.target.value); setPredictionResult(null); }}>{availablePredictionModels.map((key) => <option key={key} value={key}>{modelLabel(key)}</option>)}</select><ChevronDown size={14} /></span></label><button type="submit" className="primary-button predict-button" disabled={predictionBusy}>{predictionBusy ? <LoaderCircle size={16} className="spin" /> : <Sparkles size={16} />}{predictionBusy ? 'Predicting…' : 'Run prediction'}<ArrowRight size={15} /></button></div>
                  </form>
                )}
              </div>

              <div className={`panel prediction-result-panel ${predictionResult ? 'prediction-result-panel--ready' : ''}`}>
                <div className="result-panel-top"><div><div className="result-kicker">MODEL OUTPUT</div><h3>{predictionResult ? 'Prediction generated' : 'Awaiting input'}</h3></div><div className="result-pulse"><span /></div></div>
                {predictionResult ? <>
                  <div className="prediction-result-value"><span>Predicted {predictionResult.target}</span><strong>{predictionResult.predictions[0]?.prediction_label || riskLabel(predictionResult.predictions[0]?.prediction)}</strong></div>
                  {predictionResult.predictions[0]?.class_scores && <div className="class-score-list"><div className="class-score-heading">MODEL CLASS SCORES <span>not clinical probabilities</span></div>{Object.entries(predictionResult.predictions[0].class_scores).map(([label, score]) => <div className="class-score" key={label}><div><span>{riskLabel(label)}</span><b>{prettyMetric(score)}</b></div><div className="score-track"><span style={{ width: `${score * 100}%` }} /></div></div>)}</div>}
                  <div className="result-disclaimer"><ShieldCheck size={14} /><span>{predictionResult.notice}</span></div>
                </> : <div className="result-placeholder"><div className="placeholder-orbit"><div><Target size={24} /></div></div><p>Complete the feature form and run a prediction to see the model output.</p></div>}
              </div>
            </div>
          </section>

          <footer className="page-footer"><div className="footer-brand"><span className="footer-mark"><HeartPulse size={15} /></span><strong>medpredict<span>AI</span></strong></div><span className="footer-separator" /><span className="footer-copy">A local machine-learning workspace.</span><span className="footer-spacer" /><div className="footer-disclaimer"><ShieldCheck size={14} /><span>Research & education only · Not for clinical decisions</span></div></footer>
          <div className="bottom-note">MedPredict AI does not provide medical advice, diagnosis, or treatment recommendations.</div>
        </div>
      </main>
    </div>
  )
}

function StatCard({ icon: Icon, tone, label, value, detail }) {
  return <div className="stat-card"><div className={`stat-icon stat-icon--${tone}`}><Icon size={17} /></div><span className="stat-label">{label}</span><strong className="stat-value">{value}</strong><div className="stat-detail"><span>{detail}</span>{value !== '—' && <ArrowUpRight size={13} />}</div></div>
}

function SectionHeading({ number, icon: Icon, title, subtitle }) {
  return <div className="section-heading"><div className="section-icon-wrap"><span className="section-number">{number}</span><span className="section-icon"><Icon size={18} /></span></div><div><h2>{title}</h2><p>{subtitle}</p></div></div>
}

function CheckRow({ done, title, detail }) {
  return <div className="check-row"><span className={`check-mark ${done ? 'check-mark--done' : ''}`}>{done ? <Check size={12} /> : <span />}</span><div><strong>{title}</strong><small>{detail}</small></div></div>
}

function DataPreview({ dataset }) {
  const headers = dataset.columns.slice(0, 6)
  const extra = dataset.columns.length - headers.length
  return <div className="data-table-scroll"><table className="data-table"><thead><tr>{headers.map((column) => <th key={column.name}>{column.name}</th>)}{extra > 0 && <th>+{extra} more</th>}</tr></thead><tbody>{dataset.preview.map((row, index) => <tr key={index}>{headers.map((column) => <td key={column.name}>{row[column.name] === null ? <span className="null-cell">missing</span> : String(row[column.name])}</td>)}{extra > 0 && <td className="more-cell">…</td>}</tr>)}</tbody></table></div>
}

function EvaluationCard({ result, trainRows, testRows }) {
  const metrics = [
    ['Accuracy', result.metrics.accuracy],
    ['Macro precision', result.metrics.precision_macro],
    ['Macro recall', result.metrics.recall_macro],
    ['Macro F1', result.metrics.f1_macro],
  ]
  return <div className="panel evaluation-card"><div className="evaluation-card-heading"><span className={`evaluation-model-icon ${result.key === 'knn' ? 'is-teal' : 'is-blue'}`}>{result.key === 'knn' ? <Activity size={18} /> : <BrainCircuit size={18} />}</span><div><strong>{result.name}</strong><small>Trained on {formatNumber(trainRows)} rows <i>·</i> tested on {formatNumber(testRows)}</small></div><span className="real-data-tag"><span /> YOUR DATA</span></div>
    <div className="metric-bars">{metrics.map(([label, score]) => <div className="metric-line" key={label}><div className="metric-line-label"><span>{label}</span><strong>{prettyMetric(score)}</strong></div><div className="metric-track"><div style={{ width: `${score * 100}%` }} /></div></div>)}</div>
    <div className="confusion-wrap"><div className="confusion-heading"><span>Confusion matrix</span><small>Actual rows × predicted columns</small></div><div className="confusion-matrix" style={{ gridTemplateColumns: `minmax(68px, 1.2fr) repeat(${result.class_labels.length}, minmax(35px, 1fr))` }}><div className="matrix-corner">ACTUAL ↓<br />PREDICTED →</div>{result.class_labels.map((label, index) => <div className="matrix-header" key={`h-${index}`}>{String(label)}</div>)}{result.confusion_matrix.map((row, rowIndex) => <FragmentRow key={`r-${rowIndex}`} row={row} rowLabel={result.class_labels[rowIndex]} rowIndex={rowIndex} />)}</div></div>
    <details className="report-details"><summary>View classification report</summary><pre>{result.classification_report}</pre></details>
  </div>
}

function FragmentRow({ row, rowLabel, rowIndex }) {
  return <><div className="matrix-row-label" key={`row-label-${rowIndex}`}>{String(rowLabel)}</div>{row.map((count, columnIndex) => <div className={`matrix-cell ${rowIndex === columnIndex ? 'matrix-cell--diagonal' : ''}`} key={`${rowIndex}-${columnIndex}`}>{formatNumber(count)}</div>)}</>
}

export default App
