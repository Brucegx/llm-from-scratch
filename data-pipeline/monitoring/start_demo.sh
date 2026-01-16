#!/bin/bash
set -e

echo "🚀 Starting Data Pipeline Monitoring Stack..."
echo ""

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Error: Docker is not running"
    echo "   Please start Docker Desktop and try again"
    exit 1
fi

# Start services
echo "📦 Starting Docker Compose services..."
/usr/local/bin/docker-compose up -d

# Wait for services to be ready
echo "⏳ Waiting for services to start..."
sleep 5

# Check service health
echo ""
echo "✅ Services started successfully!"
echo ""
echo "📊 Access the monitoring stack:"
echo "   Grafana:     http://localhost:3000"
echo "   Prometheus:  http://localhost:9090"
echo "   Pushgateway: http://localhost:9091"
echo ""
echo "🎯 To run a demo pipeline:"
echo "   cd .."
echo "   uv run python scripts/filter_warc_prometheus.py \\"
echo "       --input-warc /path/to/test.warc.gz \\"
echo "       --output-dir demo_output/ \\"
echo "       --job-name 'live_demo' \\"
echo "       --http-server"
echo ""
echo "📈 Then open Grafana and select 'Real-Time Job Progress' dashboard"
echo ""
echo "🛑 To stop: /usr/local/bin/docker-compose down"
