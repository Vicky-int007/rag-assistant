terraform {
  required_version = ">= 1.3.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  type        = string
  default     = "us-east-1"
  description = "AWS region to deploy infrastructure"
}

variable "environment" {
  type        = string
  default     = "dev"
  description = "Deployment environment name"
}

# -------------------------------------------------------------
# 1. Document Storage (Amazon S3)
# -------------------------------------------------------------
resource "aws_s3_bucket" "document_bucket" {
  bucket        = "rag-document-ingestion-bucket-${var.environment}"
  force_destroy = true
  tags = {
    Environment = var.environment
    Project     = "RAG-Knowledge-Assistant"
  }
}

resource "aws_s3_bucket_public_access_block" "block_public" {
  bucket                  = aws_s3_bucket.document_bucket.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# S3 Event Notification to trigger the Ingestion Step Function / Lambda
resource "aws_s3_bucket_notification" "bucket_notification" {
  bucket = aws_s3_bucket.document_bucket.id

  lambda_function {
    lambda_function_arn = aws_lambda_function.ingest_trigger.arn
    events              = ["aws:s3:ObjectCreated:*"]
  }

  depends_on = [aws_lambda_permission.allow_s3_trigger]
}

# -------------------------------------------------------------
# 2. Vector Database (Amazon OpenSearch Service with k-NN)
# -------------------------------------------------------------
resource "aws_opensearch_domain" "vector_db" {
  domain_name    = "rag-opensearch-domain-${var.environment}"
  engine_version = "OpenSearch_2.11"

  cluster_config {
    instance_type  = "t3.medium.search" # Cost-effective for dev, change to r6g for prod
    instance_count = 1
  }

  ebs_options {
    ebs_enabled = true
    volume_size = 20
    volume_type = "gp3"
  }

  encrypt_at_rest {
    enabled = true
  }

  node_to_node_encryption {
    enabled = true
  }

  domain_endpoint_options {
    enforce_https       = true
    tls_security_policy = "Policy-Min-TLS-1-2-2019-07"
  }

  # Simple access policy (should be locked down in production using IAM & VPC endpoints)
  access_policies = <<POLICY
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {
        "AWS": "*"
      },
      "Action": "es:*",
      "Resource": "arn:aws:es:${var.aws_region}:*:domain/rag-opensearch-domain-${var.environment}/*"
    }
  ]
}
POLICY

  tags = {
    Environment = var.environment
    Project     = "RAG-Knowledge-Assistant"
  }
}

# -------------------------------------------------------------
# 3. Compute (AWS Lambda for Pipeline Orchestration)
# -------------------------------------------------------------
resource "aws_iam_role" "lambda_exec_role" {
  name = "rag-lambda-execution-role-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "lambda.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "lambda_basic_execution" {
  role       = aws_iam_role.lambda_exec_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# Custom policy for S3 reading, SageMaker (or Bedrock) access, and OpenSearch writing
resource "aws_iam_policy" "lambda_rag_policy" {
  name        = "rag-lambda-custom-policy-${var.environment}"
  description = "Allows Lambda to read S3, invoke SageMaker/Bedrock, and write to OpenSearch"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:ListBucket"
        ]
        Resource = [
          aws_s3_bucket.document_bucket.arn,
          "${aws_s3_bucket.document_bucket.arn}/*"
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "es:ESHttpGet",
          "es:ESHttpPost",
          "es:ESHttpPut",
          "es:ESHttpDelete"
        ]
        Resource = "${aws_opensearch_domain.vector_db.arn}/*"
      },
      {
        Effect = "Allow"
        Action = [
          "sagemaker:InvokeEndpoint",
          "bedrock:InvokeModel"
        ]
        Resource = "*"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "lambda_custom_attach" {
  role       = aws_iam_role.lambda_exec_role.name
  policy_arn = aws_iam_policy.lambda_rag_policy.arn
}

# Ingestion Lambda triggered by S3
resource "aws_lambda_function" "ingest_trigger" {
  filename      = "lambda_placeholder.zip" # In practice, packaged python build zip
  function_name = "rag-ingest-trigger-handler-${var.environment}"
  role          = aws_iam_role.lambda_exec_role.arn
  handler       = "handler.lambda_handler"
  runtime       = "python3.10"
  timeout       = 300
  memory_size   = 1024

  environment {
    variables = {
      ENVIRONMENT         = var.environment
      OPENSEARCH_HOST     = aws_opensearch_domain.vector_db.endpoint
      S3_BUCKET           = aws_s3_bucket.document_bucket.id
      EMBEDDING_MODEL_ARN = "arn:aws:sagemaker:${var.aws_region}:123456789012:endpoint/all-MiniLM-L6-v2-endpoint"
    }
  }
}

resource "aws_lambda_permission" "allow_s3_trigger" {
  statement_id  = "AllowExecutionFromS3"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.ingest_trigger.function_name
  principal     = "s3.amazonaws.com"
  source_arn    = aws_s3_bucket.document_bucket.arn
}

# -------------------------------------------------------------
# 4. Orchestration (AWS Step Functions)
# -------------------------------------------------------------
resource "aws_iam_role" "step_functions_role" {
  name = "rag-step-functions-role-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "states.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_policy" "step_functions_policy" {
  name = "rag-step-functions-policy-${var.environment}"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["lambda:InvokeFunction"]
        Resource = [aws_lambda_function.ingest_trigger.arn]
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "sf_policy_attach" {
  role       = aws_iam_role.step_functions_role.name
  policy_arn = aws_iam_policy.step_functions_policy.arn
}

resource "aws_sfn_state_machine" "rag_pipeline" {
  name     = "rag-document-pipeline-${var.environment}"
  role_arn = aws_iam_role.step_functions_role.arn

  # AWS Step Function Definition representing our pipeline: Ingest -> Chunk -> Embed -> Index
  definition = <<EOF
{
  "Comment": "AWS Step Function Orchestrator for RAG Ingestion Pipeline",
  "StartAt": "Stage-IngestText",
  "States": {
    "Stage-IngestText": {
      "Type": "Task",
      "Resource": "${aws_lambda_function.ingest_trigger.arn}",
      "Parameters": {
        "stage": "ingest",
        "s3_key.$": "$.detail.object.key"
      },
      "Next": "Stage-SemanticChunking"
    },
    "Stage-SemanticChunking": {
      "Type": "Task",
      "Resource": "${aws_lambda_function.ingest_trigger.arn}",
      "Parameters": {
        "stage": "chunk",
        "text.$": "$.extracted_text"
      },
      "Next": "Stage-GenerateEmbeddings"
    },
    "Stage-GenerateEmbeddings": {
      "Type": "Task",
      "Resource": "${aws_lambda_function.ingest_trigger.arn}",
      "Parameters": {
        "stage": "embed",
        "chunks.$": "$.chunks"
      },
      "Next": "Stage-WriteToOpenSearch"
    },
    "Stage-WriteToOpenSearch": {
      "Type": "Task",
      "Resource": "${aws_lambda_function.ingest_trigger.arn}",
      "Parameters": {
        "stage": "index",
        "chunks.$": "$.chunks",
        "embeddings.$": "$.embeddings"
      },
      "End": true
    }
  }
}
EOF
}

# -------------------------------------------------------------
# 5. Monitoring & Alerts (Amazon CloudWatch)
# -------------------------------------------------------------
resource "aws_cloudwatch_log_group" "lambda_logs" {
  name              = "/aws/lambda/${aws_lambda_function.ingest_trigger.function_name}"
  retention_in_days = 14
}

# CloudWatch Custom Metric Alarm: High Retrieval Latency
resource "aws_cloudwatch_metric_alarm" "high_retrieval_latency" {
  alarm_name          = "rag-high-retrieval-latency-${var.environment}"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = "2"
  metric_name         = "latency_retrieval"
  namespace           = "RAGMetrics"
  period              = "60"
  statistic           = "Average"
  threshold           = "300" # 300 ms threshold
  alarm_description   = "This alarm triggers if retrieval latency averages above 300ms."
  actions_enabled     = false
}

# CloudWatch Custom Metric Alarm: High LLM Generation Latency
resource "aws_cloudwatch_metric_alarm" "high_generation_latency" {
  alarm_name          = "rag-high-generation-latency-${var.environment}"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = "2"
  metric_name         = "latency_llm_generation"
  namespace           = "RAGMetrics"
  period              = "60"
  statistic           = "Average"
  threshold           = "3000" # 3 seconds threshold
  alarm_description   = "This alarm triggers if LLM generation latency averages above 3 seconds."
  actions_enabled     = false
}

# Outputs
output "s3_bucket_name" {
  value       = aws_s3_bucket.document_bucket.id
  description = "The name of the document S3 bucket"
}

output "opensearch_endpoint" {
  value       = aws_opensearch_domain.vector_db.endpoint
  description = "The connection endpoint for the Vector Store (OpenSearch)"
}

output "step_function_arn" {
  value       = aws_sfn_state_machine.rag_pipeline.arn
  description = "ARN of the Step Function Orchestrator"
}
