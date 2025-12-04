import React from 'react';

interface TokenExpertTableProps {
    tokenExperts: { token: string; experts: number[] }[];
}

const TokenExpertTable: React.FC<TokenExpertTableProps> = ({ tokenExperts }) => {
    return (
        <div>
            <h2>Token to Expert Mapping</h2>
            <table>
                <thead>
                    <tr>
                        <th>Token</th>
                        <th>Experts</th>
                    </tr>
                </thead>
                <tbody>
                    {tokenExperts.map((item, index) => (
                        <tr key={index}>
                            <td>{item.token}</td>
                            <td>{item.experts.join(', ')}</td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
};

export default TokenExpertTable;