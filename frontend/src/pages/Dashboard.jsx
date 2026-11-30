import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate, useOutletContext } from 'react-router-dom';
import { apiService } from '../services/api';
import { Users, CheckCircle2, Award, Layers, FileText, ArrowRight, ShieldCheck, Download } from 'lucide-react';

const Dashboard = () => {
  const navigate = useNavigate();
  const context = useOutletContext();
  const refreshTrigger = context?.refreshTrigger || 0;
  const [candidates, setCandidates] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [validationSummary, setValidationSummary] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchDashboardData = useCallback(async () => {
    setLoading(true);
    try {
      const [candData, docsData, infoData, valData] = await Promise.all([
        apiService.getCandidates(), apiService.getDocuments(),
        apiService.getModelInfo().catch(() => null),
        apiService.getValidationSummary().catch(() => null),
      ]);
      setCandidates(Array.isArray(candData) ? candData : []);
      setDocuments(Array.isArray(docsData) ? docsData : []);
      if (infoData) setModelInfo(infoData);
      if (valData) setValidationSummary(valData);
    } catch (err) {
      console.error('Failed to load dashboard data:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { fetchDashboardData(); }, [fetchDashboardData, refreshTrigger]);

  const totalCandidates = candidates.length;
  const totalDocuments = documents.length;
  const verifiedDocs = documents.filter((d) => d.status === 'CLASSIFIED').length;
  const reviewRequiredDocs = documents.filter((d) => ['NEEDS_REVIEW', 'UNKNOWN', 'ERROR'].includes(d.status)).length;
  const pendingDocs = totalDocuments - verifiedDocs - reviewRequiredDocs;
  const classBreakdown = {
    'Caste Validity Certificate': documents.filter((d) => d.document_type === 'CASTE_VALIDITY_CERTIFICATE').length,
    'Caste Certificate': documents.filter((d) => d.document_type === 'CASTE_CERTIFICATE').length,
    'Caste Validity Receipt': documents.filter((d) => d.document_type === 'CASTE_VALIDITY_RECEIPT').length,
    'Proforma-O (Minority)': documents.filter((d) => d.document_type === 'PROFORMA_O').length,
    'School Leaving Certificate': documents.filter((d) => d.document_type === 'LEAVING_CERTIFICATE').length,
    'Non-Creamy Layer / Out-of-Scope': documents.filter((d) => d.document_type === 'UNKNOWN_OUT_OF_SCOPE').length,
  };

  return (
    <div className="space-y-6">
      <div className="bg-gradient-to-r from-[#0B1B2B] via-[#0F2942] to-[#1A3D60] rounded-2xl p-6 text-white shadow-lg border border-slate-700 relative overflow-hidden">
        <div className="absolute right-0 top-0 bottom-0 w-1/3 bg-radial from-amber-500/10 to-transparent pointer-events-none" />
        <div className="flex flex-wrap items-center justify-between gap-4 relative z-10">
          <div>
            <span className="text-[10px] font-bold uppercase tracking-widest text-amber-400 bg-amber-950/60 px-2.5 py-0.5 rounded border border-amber-500/40">GOVERNMENT OF MAHARASHTRA • राज्य सामाईक प्रवेश परीक्षा कक्ष</span>
            <h1 className="text-2xl font-black tracking-tight text-white mt-2">Admissions Regulating Authority Scrutiny Portal</h1>
            <p className="text-xs text-slate-300 max-w-2xl mt-1 leading-relaxed">Automated AI verification and broad classification engine for centralized admission certificates. Powered by fine-tuned multimodal LayoutLMv3 vision-layout-text neural networks.</p>
          </div>
          <button onClick={() => navigate('/incoming')} className="bg-gradient-to-r from-amber-400 to-amber-500 hover:from-amber-500 hover:to-amber-600 text-slate-950 font-bold px-4 py-2.5 rounded-xl text-xs shadow-md transition flex items-center space-x-2 cursor-pointer"><span>Go to Document Scrutiny</span><ArrowRight size={14} /></button>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <Metric title="Enrolled Students" value={loading ? '...' : totalCandidates} note="Live candidate registry" icon={<Users size={24} />} />
        <Metric title="Vault Documents" value={loading ? '...' : totalDocuments} note="Temporary free-tier storage" icon={<FileText size={24} />} />
        <Metric title="Officer Review Queue" value={loading ? '...' : reviewRequiredDocs} note={verifiedDocs + ' approved; ' + pendingDocs + ' not yet processed'} icon={<CheckCircle2 size={24} />} />
        <Metric title="Classification Mode" value={modelInfo?.classifier_mode === 'trained_layoutlm' ? 'LayoutLMv3' : 'CPU fallback'} note="Tesseract OCR + text rules; officer review required" icon={<Award size={24} />} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-white rounded-xl p-5 border border-slate-200 shadow-xs space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100"><div><h3 className="text-sm font-bold text-slate-900">Broad Category Classification Breakdown</h3><p className="text-xs text-slate-500">Distribution across official admission certificate types</p></div><button onClick={() => navigate('/incoming')} className="text-xs font-bold text-blue-700 hover:text-blue-900 flex items-center space-x-1 cursor-pointer">View All <ArrowRight size={13} /></button></div>
          <div className="space-y-3">{Object.entries(classBreakdown).map(([name, count]) => { const pct = totalDocuments > 0 ? (count / totalDocuments) * 100 : 0; return <div key={name} className="space-y-1"><div className="flex justify-between text-xs font-semibold"><span>{name}</span><span className="text-slate-600 font-mono font-bold">{count} ({pct.toFixed(0)}%)</span></div><div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden"><div className="h-full bg-gradient-to-r from-blue-700 to-indigo-600 rounded-full transition-all duration-500" style={{ width: String(Math.max(pct, count > 0 ? 5 : 0)) + '%' }} /></div></div>; })}</div>
        </div>
        <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-xs space-y-4 flex flex-col justify-between">
          <div><h3 className="text-sm font-bold text-slate-900 pb-3 border-b border-slate-100 flex items-center gap-2"><Layers size={16} className="text-blue-700" />Document Scrutiny Pipeline</h3><ul className="text-xs text-slate-600 space-y-2.5 mt-3"><li><strong>Ingestion & Preprocessing:</strong> Normalizes PDF/image uploads and validates orientation.</li><li><strong>Bilingual OCR Extraction:</strong> Probes Marathi/English script and extracts text tokens with spatial coordinates.</li><li><strong>Multimodal LayoutLMv3:</strong> Uses visual layout and text for document classification.</li><li><strong>Hybrid Gatekeeper & OOD:</strong> Routes non-reservation files to Out-of-Scope.</li><li><strong>Real-Time WebSocket Sync:</strong> Broadcasts classification state to the officer dashboard.</li></ul></div>
          <button onClick={() => navigate('/candidates')} className="w-full bg-[#0F2942] hover:bg-[#1A3D60] text-amber-300 py-2.5 px-4 rounded-lg text-xs font-bold transition shadow-xs flex items-center justify-center space-x-2 cursor-pointer">Open Candidate Registry <ArrowRight size={14} /></button>
        </div>
      </div>

      <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-100">
          <div><h3 className="text-sm font-bold text-slate-900 flex items-center gap-2"><ShieldCheck size={16} className="text-emerald-600" />Phase 2: Attribute Extraction CSVs & Cross-Document Validation</h3><p className="text-xs text-slate-500 mt-0.5">Download ARA-mandated document-specific CSVs or review candidate dossier discrepancies.</p></div>
          {validationSummary && <div className="flex items-center gap-2 text-[11px] font-bold"><span className="bg-emerald-50 text-emerald-800 border border-emerald-200 px-2.5 py-1 rounded-lg">{validationSummary.status_counts?.VERIFIED_ADMISSION_READY || 0} Ready</span><span className="bg-rose-50 text-rose-800 border border-rose-200 px-2.5 py-1 rounded-lg">{validationSummary.flagged_count || 0} Flagged Dossiers</span></div>}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {[{ type: 'master', title: 'Master Candidate Dossier', desc: 'All docs + cross-check audit flags' }, { type: 'cvc', title: 'Caste Validity (CVC) CSV', desc: 'VC No, Decision No, District, Validity' }, { type: 'lc', title: 'Leaving Certificate (LC) CSV', desc: 'GR No, Serial No, DOB, Caste, UDISE' }, { type: 'proforma_o', title: 'Proforma-O Minority CSV', desc: 'Minority Type, Community, Domicile' }].map((item) => <a key={item.type} href={apiService.getPhase2ExportCsvUrl(item.type)} download className="flex items-center justify-between p-3 rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-emerald-50 hover:border-emerald-300 transition group"><div><p className="text-xs font-bold text-slate-900 group-hover:text-emerald-900">{item.title}</p><p className="text-[10px] text-slate-500 mt-0.5">{item.desc}</p></div><Download size={15} className="text-slate-400 group-hover:text-emerald-700 shrink-0 ml-2" /></a>)}
        </div>
      </div>
    </div>
  );
};

const Metric = ({ title, value, note, icon }) => (
  <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs flex items-center justify-between">
    <div><span className="text-xs font-bold text-slate-500 uppercase tracking-wider">{title}</span><p className="text-2xl font-black text-slate-900 mt-1">{value}</p><span className="text-[10px] text-slate-600 font-semibold bg-slate-100 px-1.5 py-0.5 rounded mt-1 inline-block">{note}</span></div>
    <div className="w-12 h-12 rounded-xl bg-blue-50 text-blue-800 flex items-center justify-center">{icon}</div>
  </div>
);

export default Dashboard;
