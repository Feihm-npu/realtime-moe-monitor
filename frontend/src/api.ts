import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000'; // Adjust the base URL according to your backend configuration

export const submitPrompt = async (prompt) => {
    try {
        const response = await axios.post(`${API_BASE_URL}/api/prompt`, { prompt });
        return response.data;
    } catch (error) {
        console.error('Error submitting prompt:', error);
        throw error;
    }
};

export const getExpertStats = async () => {
    try {
        const response = await axios.get(`${API_BASE_URL}/api/expert-stats`);
        return response.data;
    } catch (error) {
        console.error('Error fetching expert stats:', error);
        throw error;
    }
};