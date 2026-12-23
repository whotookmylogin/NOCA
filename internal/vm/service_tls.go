// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package vm

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/pem"
	"fmt"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/NVIDIA/NOCA/internal/config"
)

const (
	serviceTLSValidity           = 365 * 24 * time.Hour
	serviceTLSClockSkewAllowance = time.Hour
)

type ServiceTLSMaterial struct {
	CACertificate     string
	ServerCertificate string
	ServerPrivateKey  string
}

// GenerateServiceTLSMaterial issues a private CA and server certificate for HTTPS controller access.
func GenerateServiceTLSMaterial(host string, now time.Time) (*ServiceTLSMaterial, error) {
	return generateServiceTLSMaterial(host, now)
}

func generateServiceTLSMaterial(host string, now time.Time) (*ServiceTLSMaterial, error) {
	host = strings.TrimSpace(host)
	if host == "" {
		return nil, fmt.Errorf("service TLS host is required")
	}

	caKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, fmt.Errorf("generate service TLS CA key: %w", err)
	}
	serverKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, fmt.Errorf("generate service TLS server key: %w", err)
	}

	caSerial, err := randomCertificateSerial()
	if err != nil {
		return nil, err
	}
	serverSerial, err := randomCertificateSerial()
	if err != nil {
		return nil, err
	}
	notBefore := now.Add(-serviceTLSClockSkewAllowance)
	caTemplate := &x509.Certificate{
		SerialNumber:          caSerial,
		Subject:               pkix.Name{CommonName: "NOCA VM Service CA"},
		NotBefore:             notBefore,
		NotAfter:              now.Add(serviceTLSValidity + 24*time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign,
	}
	caDER, err := x509.CreateCertificate(rand.Reader, caTemplate, caTemplate, &caKey.PublicKey, caKey)
	if err != nil {
		return nil, fmt.Errorf("create service TLS CA certificate: %w", err)
	}
	// Parse the issued CA: CreateCertificate generates its SubjectKeyId without
	// updating the template. The leaf needs that ID for its AuthorityKeyId.
	caCertificate, err := x509.ParseCertificate(caDER)
	if err != nil {
		return nil, fmt.Errorf("parse service TLS CA certificate: %w", err)
	}

	serverTemplate := &x509.Certificate{
		SerialNumber: serverSerial,
		Subject:      pkix.Name{CommonName: host},
		NotBefore:    notBefore,
		NotAfter:     now.Add(serviceTLSValidity),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{"localhost"},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	if ip := net.ParseIP(host); ip != nil {
		if !ip.Equal(serverTemplate.IPAddresses[0]) {
			serverTemplate.IPAddresses = append(serverTemplate.IPAddresses, ip)
		}
	} else {
		serverTemplate.DNSNames = append(serverTemplate.DNSNames, host)
	}
	serverDER, err := x509.CreateCertificate(rand.Reader, serverTemplate, caCertificate, &serverKey.PublicKey, caKey)
	if err != nil {
		return nil, fmt.Errorf("create service TLS server certificate: %w", err)
	}
	serverKeyDER, err := x509.MarshalECPrivateKey(serverKey)
	if err != nil {
		return nil, fmt.Errorf("encode service TLS server key: %w", err)
	}

	return &ServiceTLSMaterial{
		CACertificate: string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER})),
		ServerCertificate: string(pem.EncodeToMemory(&pem.Block{
			Type:  "CERTIFICATE",
			Bytes: serverDER,
		})),
		ServerPrivateKey: string(pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: serverKeyDER})),
	}, nil
}

func randomCertificateSerial() (*big.Int, error) {
	limit := new(big.Int).Lsh(big.NewInt(1), 128)
	serial, err := rand.Int(rand.Reader, limit)
	if err != nil {
		return nil, fmt.Errorf("generate certificate serial: %w", err)
	}
	return serial, nil
}

func ServiceTLSCAPath(vmID string) string {
	hash := sha256.Sum256([]byte(vmID))
	return filepath.Join(config.ServiceTLSDir(), hex.EncodeToString(hash[:]), "ca.pem")
}

func saveServiceTLSCA(vmID, certificate string) error {
	if strings.TrimSpace(vmID) == "" {
		return fmt.Errorf("VM ID is required to save service TLS CA")
	}
	if strings.TrimSpace(certificate) == "" {
		return fmt.Errorf("service TLS CA certificate is required")
	}
	path := ServiceTLSCAPath(vmID)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return fmt.Errorf("create service TLS CA directory: %w", err)
	}
	if err := os.Chmod(config.ServiceTLSDir(), 0o700); err != nil {
		return fmt.Errorf("protect service TLS directory: %w", err)
	}
	if err := os.Chmod(filepath.Dir(path), 0o700); err != nil {
		return fmt.Errorf("protect VM service TLS directory: %w", err)
	}
	if err := writeAtomicPrivateFile(path, []byte(certificate), "service TLS CA certificate"); err != nil {
		return fmt.Errorf("save service TLS CA certificate: %w", err)
	}
	return os.Chmod(path, 0o600)
}

func deleteServiceTLSCA(vmID string) error {
	path := ServiceTLSCAPath(vmID)
	if err := os.RemoveAll(filepath.Dir(path)); err != nil {
		return fmt.Errorf("delete service TLS CA certificate: %w", err)
	}
	return nil
}
