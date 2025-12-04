import React from 'react';

interface ExpertStat {
    expertId: number;
    frequency: number;
    averageGate: number;
}

interface ExpertStatsProps {
    expertStats: ExpertStat[];
}

const ExpertStats: React.FC<ExpertStatsProps> = ({ expertStats }) => {
    return (
        <div className="expert-stats">
            <h2>Expert Usage Statistics</h2>
            <table>
                <thead>
                    <tr>
                        <th>Expert ID</th>
                        <th>Frequency</th>
                        <th>Average Gate Value</th>
                    </tr>
                </thead>
                <tbody>
                    {expertStats.map((stat) => (
                        <tr key={stat.expertId}>
                            <td>{stat.expertId}</td>
                            <td>{stat.frequency}</td>
                            <td>{stat.averageGate.toFixed(4)}</td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
};

export default ExpertStats;