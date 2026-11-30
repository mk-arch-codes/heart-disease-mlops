#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu VM (Oracle Cloud Always Free, ARM) as a k3s
# Kubernetes node running the API + Prometheus + Grafana.
# Run from the repo root on the VM:  GRAFANA_PASSWORD=... ./deploy/setup-vm.sh
set -euo pipefail

: "${GRAFANA_PASSWORD:?set GRAFANA_PASSWORD (Grafana admin login)}"
PUBLIC_IP="${PUBLIC_IP:-$(curl -fsS https://ifconfig.me)}"
GRAFANA_HOST="grafana.${PUBLIC_IP}.sslip.io"

echo "==> Opening port 80 in the VM firewall (Oracle Ubuntu images block it by default)"
if ! sudo iptables -C INPUT -p tcp --dport 80 -j ACCEPT 2>/dev/null; then
  sudo iptables -I INPUT 1 -p tcp --dport 80 -j ACCEPT
  sudo netfilter-persistent save || true
fi

echo "==> Installing k3s"
command -v k3s >/dev/null || curl -sfL https://get.k3s.io | sh -
# Private copy of the admin login for this user only (the k3s original stays root-only).
mkdir -p ~/.kube
sudo install -m 600 -o "$(id -u)" -g "$(id -g)" /etc/rancher/k3s/k3s.yaml ~/.kube/config
export KUBECONFIG=~/.kube/config
kubectl wait --for=condition=Ready node --all --timeout=120s

echo "==> Installing helm"
command -v helm >/dev/null || curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash

echo "==> Deploying the API"
kubectl apply -f deploy/k8s/
kubectl -n heart rollout status deploy/heart-api --timeout=180s

echo "==> Installing Prometheus + Grafana"
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo update >/dev/null
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace \
  -f deploy/monitoring/values.yaml \
  --set "grafana.ingress.hosts[0]=${GRAFANA_HOST}" \
  --set "grafana.adminPassword=${GRAFANA_PASSWORD}" \
  --wait --timeout 10m
kubectl apply -f deploy/monitoring/servicemonitor.yaml -f deploy/monitoring/dashboard.yaml

echo "==> Making a read-only public link to the dashboard"
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80 >/dev/null 2>&1 &
PF=$!; trap 'kill $PF 2>/dev/null' EXIT
G="curl -fsS -u admin:${GRAFANA_PASSWORD} -H content-type:application/json http://localhost:3000"
for _ in $(seq 1 30); do $G/api/dashboards/uid/heart-api >/dev/null 2>&1 && break; sleep 5; done
TOKEN=$($G/api/dashboards/uid/heart-api/public-dashboards/ | python3 -c 'import json,sys; print(json.load(sys.stdin).get("accessToken",""))' || true)
[ -n "$TOKEN" ] || TOKEN=$($G/api/dashboards/uid/heart-api/public-dashboards -X POST \
  -d '{"isEnabled": true, "share": "public", "timeSelectionEnabled": true}' |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["accessToken"])')

echo
echo "API:        http://${PUBLIC_IP}/docs   (POST http://${PUBLIC_IP}/predict)"
echo "Dashboard:  http://${GRAFANA_HOST}/public-dashboards/${TOKEN}   (read-only, no login)"
echo "Grafana:    http://${GRAFANA_HOST}   (admin / \$GRAFANA_PASSWORD)"
