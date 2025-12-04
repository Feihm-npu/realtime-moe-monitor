import React, { useState } from 'react';
import './styles.css';
import PromptInput from './components/PromptInput';
import TokenExpertTable from './components/TokenExpertTable';
import ExpertStats from './components/ExpertStats';
import LiveStreamViewer from './components/LiveStreamViewer';
import { fetchModelOutput } from './api';

const App: React.FC = () => {
    const [prompt, setPrompt] = useState('');
    const [modelOutput, setModelOutput] = useState<string | null>(null);
    const [tokenExperts, setTokenExperts] = useState<any[]>([]);
    const [expertStats, setExpertStats] = useState<any>(null);

    const handlePromptSubmit = async (inputPrompt: string) => {
        setPrompt(inputPrompt);
        const response = await fetchModelOutput(inputPrompt);
        if (response) {
            setModelOutput(response.output);
            setTokenExperts(response.tokenExperts);
            setExpertStats(response.expertStats);
        }
    };

    return (
        <div className="App">
            <h1>Real-Time MoE Monitor</h1>
            <PromptInput onSubmit={handlePromptSubmit} />
            {modelOutput && (
                <div>
                    <h2>Model Output</h2>
                    <p>{modelOutput}</p>
                </div>
            )}
            {tokenExperts.length > 0 && (
                <TokenExpertTable experts={tokenExperts} />
            )}
            {expertStats && (
                <ExpertStats stats={expertStats} />
            )}
            <LiveStreamViewer />
        </div>
    );
};

export default App;