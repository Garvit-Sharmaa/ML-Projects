"use client";

import { useEffect, useState } from 'react';

type Project = {
  id: string;
  title: string;
  description: string;
  type: string;
  status_url: string | null;
  is_running: boolean;
};

export default function Home() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeProject, setActiveProject] = useState<Project | null>(null);

  const fetchProjects = async () => {
    try {
      const res = await fetch('http://localhost:8080/api/projects');
      const data = await res.json();
      setProjects(data);
    } catch (err) {
      console.error("Failed to fetch projects. Is the backend running?", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchProjects();
    const interval = setInterval(fetchProjects, 5000);
    return () => clearInterval(interval);
  }, []);

  // Mouse tracking for card glow effect
  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      const cards = document.querySelectorAll('.card');
      cards.forEach((card) => {
        const rect = card.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        (card as HTMLElement).style.setProperty('--mouse-x', `${x}px`);
        (card as HTMLElement).style.setProperty('--mouse-y', `${y}px`);
      });
    };
    
    document.addEventListener('mousemove', handleMouseMove);
    return () => document.removeEventListener('mousemove', handleMouseMove);
  }, []);

  const toggleProject = async (project: Project) => {
    const action = project.is_running ? 'stop' : 'start';
    // Optimistic update
    setProjects(prev => prev.map(p => p.id === project.id ? { ...p, is_running: !p.is_running } : p));
    
    try {
      const res = await fetch(`http://localhost:8080/api/projects/${project.id}/${action}`, {
        method: 'POST'
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      await fetchProjects();
    } catch (err) {
      console.error(`Failed to ${action} project`, err);
      await fetchProjects(); // Revert on failure
    }
  };

  return (
    <main>
      <div className="bg-glow"></div>
      <div className="container">
        <header className="header">
          <h1>Nexus ML Hub</h1>
          <p>A unified interface for production-grade Machine Learning microservices.</p>
        </header>

        {loading ? (
          <div style={{ textAlign: 'center', color: '#888' }}>Initializing Systems...</div>
        ) : (
          <div className="grid">
            {projects.map((project) => (
              <div className="card" key={project.id}>
                <div className="card-header">
                  <span className={`badge ${project.type}`}>{project.type}</span>
                  <div>
                    <span className={`status-indicator ${project.is_running ? 'status-online' : 'status-offline'}`}></span>
                    <span style={{ fontSize: '0.8rem', color: '#888' }}>
                      {project.is_running ? 'Online' : 'Offline'}
                    </span>
                  </div>
                </div>
                <h2>{project.title}</h2>
                <p>{project.description}</p>
                <div className="card-actions">
                  <button 
                    className={project.is_running ? 'btn-danger' : 'btn-primary'}
                    onClick={() => toggleProject(project)}
                  >
                    {project.is_running ? 'Stop Service' : 'Boot Server'}
                  </button>
                  {project.is_running && project.status_url && (
                    <button 
                      className="btn-secondary"
                      onClick={() => setActiveProject(project)}
                    >
                      Open UI
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {activeProject && activeProject.status_url && (
        <div className="modal-overlay" onClick={() => setActiveProject(null)}>
          <div className="modal-content" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <h2>{activeProject.title} Interface</h2>
              <div className="modal-actions">
                <a 
                  href={activeProject.status_url} 
                  target="_blank" 
                  rel="noopener noreferrer"
                  className="btn-secondary"
                  style={{ textDecoration: 'none', fontSize: '0.8rem', padding: '0.5rem 1rem' }}
                >
                  Open in New Tab ↗
                </a>
                <button className="close-btn" onClick={() => setActiveProject(null)}>×</button>
              </div>
            </div>
            <div className="modal-body">
              <iframe 
                src={activeProject.status_url} 
                title={`${activeProject.title} Interface`}
                allow="camera; microphone"
              />
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
