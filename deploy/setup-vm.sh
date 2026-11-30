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
command -v k3s >/dev/null || curl -sfL https://get.k3s.io | sh -s - --write-kubeconfig-mode 644
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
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

echo
echo "API:      http://${PUBLIC_IP}/docs   (POST http://${PUBLIC_IP}/predict)"
echo "Grafana:  http://${GRAFANA_HOST}   (anonymous view; admin / \$GRAFANA_PASSWORD to edit)"
