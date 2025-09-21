# PowerShell script to combine all code files into one text file
# Excludes node_modules, .next, and other common build/cache directories

$outputFile = "combined-codebase.txt"
$excludedDirs = @("node_modules", "venv", ".next", ".git", "dist", "build", ".cache", "coverage")
$excludedFiles = @("package-lock.json", "*.log", "*.lock", "*.min.js", "*.min.css")

# File extensions to include (add more as needed)
$codeExtensions = @(
    "*.ts", "*.tsx", "*.js", "*.jsx", "*.json", "*.css", "*.scss", "*.sass", "*.py"
    "*.html", "*.md", "*.yml", "*.yaml", "*.toml", "*.config.*", "*.mjs", "*.cjs"
)

Write-Host "Combining codebase files..." -ForegroundColor Green
Write-Host "Output file: $outputFile" -ForegroundColor Yellow

# Clear the output file if it exists
if (Test-Path $outputFile) {
    Remove-Item $outputFile
}

# Add header to the output file
Add-Content -Path $outputFile -Value "COMBINED CODEBASE - $(Get-Date)"
Add-Content -Path $outputFile -Value "=" * 80
Add-Content -Path $outputFile -Value ""

# Function to check if a directory should be excluded
function Should-ExcludeDirectory($dirPath) {
    $dirName = Split-Path $dirPath -Leaf
    return $excludedDirs -contains $dirName
}

# Function to check if a file should be excluded
function Should-ExcludeFile($filePath) {
    $fileName = Split-Path $filePath -Leaf
    foreach ($pattern in $excludedFiles) {
        if ($fileName -like $pattern) {
            return $true
        }
    }
    return $false
}

# Function to get file extension pattern match
function Should-IncludeFile($filePath) {
    $fileName = Split-Path $filePath -Leaf
    foreach ($pattern in $codeExtensions) {
        if ($fileName -like $pattern) {
            return $true
        }
    }
    return $false
}

# Recursively process directories
function Process-Directory($currentDir) {
    # Skip if this directory should be excluded
    if (Should-ExcludeDirectory $currentDir) {
        Write-Host "Skipping directory: $currentDir" -ForegroundColor Gray
        return
    }

    # Process files in current directory
    Get-ChildItem -Path $currentDir -File | ForEach-Object {
        $filePath = $_.FullName
        $relativePath = $filePath.Replace((Get-Location).Path + "\", "")
        
        # Check if file should be included
        if ((Should-IncludeFile $filePath) -and -not (Should-ExcludeFile $filePath)) {
            Write-Host "Adding file: $relativePath" -ForegroundColor Cyan
            
            # Add file header
            Add-Content -Path $outputFile -Value ""
            Add-Content -Path $outputFile -Value "// FILE: $relativePath"
            Add-Content -Path $outputFile -Value "// " + "-" * 78
            Add-Content -Path $outputFile -Value ""
            
            # Add file content
            try {
                $content = Get-Content -Path $filePath -Raw -ErrorAction Stop
                if ($content) {
                    Add-Content -Path $outputFile -Value $content
                } else {
                    Add-Content -Path $outputFile -Value "// (Empty file)"
                }
            }
            catch {
                Add-Content -Path $outputFile -Value "// Error reading file: $($_.Exception.Message)"
            }
            
            Add-Content -Path $outputFile -Value ""
            Add-Content -Path $outputFile -Value "// END OF FILE: $relativePath"
            Add-Content -Path $outputFile -Value "=" * 80
        }
    }

    # Process subdirectories
    Get-ChildItem -Path $currentDir -Directory | ForEach-Object {
        Process-Directory $_.FullName
    }
}

# Start processing from current directory
Process-Directory (Get-Location).Path

Write-Host ""
Write-Host "Codebase combination complete!" -ForegroundColor Green
Write-Host "Output saved to: $outputFile" -ForegroundColor Yellow

# Display some stats
if (Test-Path $outputFile) {
    $fileSize = (Get-Item $outputFile).Length
    $fileSizeKB = [math]::Round($fileSize / 1KB, 2)
    Write-Host "File size: $fileSizeKB KB" -ForegroundColor Yellow
    
    $lineCount = (Get-Content $outputFile | Measure-Object -Line).Lines
    Write-Host "Total lines: $lineCount" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "To run this script, save it as 'combine-codebase.ps1' and run:" -ForegroundColor Magenta
Write-Host ".\combine-codebase.ps1" -ForegroundColor White