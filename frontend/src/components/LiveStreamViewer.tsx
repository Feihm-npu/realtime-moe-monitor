import React, { useState, useEffect } from 'react';
import { fetchModelOutput } from '../api';
import TokenExpertTable from './TokenExpertTable';
import ExpertStats from './ExpertStats';

const LiveStreamViewer: React.FC = () => {
    const [prompt, setPrompt] = useState('');
    const [modelOutput, setModelOutput] = useState('');
    const [tokenExperts, setTokenExperts] = useState<any[]>([]);
    const [expertStats, setExpertStats] = useState<any>({});
    const [loading, setLoading] = useState(false);

    const handlePromptChange = (event: React.ChangeEvent<HTMLInputElement>) => {
        setPrompt(event.target.value);
    };

    const handleSubmit = async (event: React.FormEvent) => {
        event.preventDefault();
        setLoading(true);
        const response = await fetchModelOutput(prompt);
        setModelOutput(response.output);
        setTokenExperts(response.tokenExperts);
        setExpertStats(response.expertStats);
        setLoading(false);
    };

    return (
        <div className="live-stream-viewer">
            <h1>Live Stream Viewer</h1>
            <form onSubmit={handleSubmit}>
                <input
                    type="text"
                    value={prompt}
                    onChange={handlePromptChange}
                    placeholder="Enter your prompt"
                    required
                />
                <button type="submit" disabled={loading}>
                    {loading ? 'Loading...' : 'Submit'}
                </button>
            </form>
            <div className="model-output">
                <h2>Model Output</h2>
                <p>{modelOutput}</p>
            </div>
            <TokenExpertTable tokenExperts={tokenExperts} />
            <ExpertStats expertStats={expertStats} />
        </div>
    );
};

export default LiveStreamViewer;