import React, { useState } from 'react';
import { submitPrompt } from '../api';

const PromptInput: React.FC = () => {
    const [prompt, setPrompt] = useState('');
    const [output, setOutput] = useState('');
    const [expertStats, setExpertStats] = useState<any>(null);
    const [loading, setLoading] = useState(false);

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        setLoading(true);
        setOutput('');
        setExpertStats(null);

        try {
            const response = await submitPrompt(prompt);
            setOutput(response.output);
            setExpertStats(response.expertStats);
        } catch (error) {
            console.error('Error submitting prompt:', error);
            setOutput('Error occurred while processing the prompt.');
        } finally {
            setLoading(false);
        }
    };

    return (
        <div>
            <form onSubmit={handleSubmit}>
                <textarea
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    placeholder="Enter your prompt here..."
                    rows={4}
                    cols={50}
                    required
                />
                <button type="submit" disabled={loading}>
                    {loading ? 'Processing...' : 'Submit'}
                </button>
            </form>
            {output && (
                <div>
                    <h3>Model Output:</h3>
                    <p>{output}</p>
                </div>
            )}
            {expertStats && (
                <div>
                    <h3>Expert Usage Statistics:</h3>
                    <pre>{JSON.stringify(expertStats, null, 2)}</pre>
                </div>
            )}
        </div>
    );
};

export default PromptInput;